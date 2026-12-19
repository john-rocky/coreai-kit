import Foundation

/// One HTTP file transfer whose failure carries URLSession resume data, when the server allows it.
///
/// swift-huggingface 0.x passes that data on when `downloadFile` is interrupted. From 1.0.1
/// `downloadFile` resumes through the client's cache instead, and without a cache, which is how
/// ModelStore uses it, an interrupted file restarts at byte zero. Owning the transfer keeps
/// retries resumable on every version.
enum ResumableDownload {
    struct StatusError: Error {
        let statusCode: Int
    }

    /// Transfers one file to `destination`, replacing what is there.
    /// - Throws: `StatusError` for a non-2xx response, the `URLError` of the transfer, or the
    ///   file-system error of the move.
    static func run(
        _ request: URLRequest, resumeData: Data?, configuration: URLSessionConfiguration,
        to destination: URL, progress: Progress
    ) async throws {
        // A transfer without resume data starts over; a resumed one reports its offset.
        if resumeData == nil { progress.completedUnitCount = 0 }
        let transfer = Transfer(destination: destination, progress: progress)
        // A session-level delegate: download(for:delegate:) omits the byte callbacks.
        let session = URLSession(configuration: configuration, delegate: transfer, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        let task = resumeData.map { session.downloadTask(withResumeData: $0) }
            ?? session.downloadTask(with: request)
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { transfer.start(task, continuation: $0) }
        } onCancel: {
            transfer.cancel(task)
        }
    }

    // `lock` guards the start and cancel state. The rest is confined to the session's serial
    // delegate queue once the task has started.
    private final class Transfer: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
        private let destination: URL
        private let progress: Progress
        private var result: Result<Void, Error> = .failure(URLError(.badServerResponse))
        private let lock = NSLock()
        private var continuation: CheckedContinuation<Void, Error>?
        private var isCancelled = false

        init(destination: URL, progress: Progress) {
            self.destination = destination
            self.progress = progress
        }

        func start(_ task: URLSessionTask, continuation: CheckedContinuation<Void, Error>) {
            let isCancelled = lock.withLock {
                self.continuation = continuation
                return self.isCancelled
            }
            if isCancelled { task.cancel() } else { task.resume() }
        }

        func cancel(_ task: URLSessionTask) {
            let hasStarted = lock.withLock {
                isCancelled = true
                return continuation != nil
            }
            // Before the start there is no continuation to receive the result; start() cancels.
            if hasStarted { task.cancel() }
        }

        func urlSession(
            _ session: URLSession, task: URLSessionTask,
            willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
            completionHandler: @escaping (URLRequest?) -> Void
        ) {
            var request = request
            // The Hub redirects large files to a CDN, which must not see the user's token.
            let from = response.url, to = request.url
            if from?.scheme != to?.scheme || from?.host != to?.host || from?.port != to?.port {
                request.setValue(nil, forHTTPHeaderField: "Authorization")
            }
            completionHandler(request)
        }

        func urlSession(
            _ session: URLSession, downloadTask: URLSessionDownloadTask,
            didWriteData bytesWritten: Int64, totalBytesWritten: Int64,
            totalBytesExpectedToWrite: Int64
        ) {
            guard isSuccess(downloadTask.response) else { return }
            progress.completedUnitCount += bytesWritten
        }

        func urlSession(
            _ session: URLSession, downloadTask: URLSessionDownloadTask,
            didResumeAtOffset fileOffset: Int64, expectedTotalBytes: Int64
        ) {
            progress.completedUnitCount = fileOffset
        }

        func urlSession(
            _ session: URLSession, downloadTask: URLSessionDownloadTask,
            didFinishDownloadingTo location: URL
        ) {
            guard isSuccess(downloadTask.response) else {
                if let response = downloadTask.response as? HTTPURLResponse {
                    result = .failure(StatusError(statusCode: response.statusCode))
                }
                return
            }
            // The file at `location` is deleted when this method returns.
            result = Result {
                try FileManager.default.createDirectory(
                    at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
                try? FileManager.default.removeItem(at: destination)
                try FileManager.default.moveItem(at: location, to: destination)
            }
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
            let continuation = lock.withLock {
                defer { self.continuation = nil }
                return self.continuation
            }
            continuation?.resume(with: error.map { .failure($0) } ?? result)
        }

        private func isSuccess(_ response: URLResponse?) -> Bool {
            (response as? HTTPURLResponse).map { (200..<300).contains($0.statusCode) } ?? false
        }
    }
}
