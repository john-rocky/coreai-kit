// swift-huggingface 0.x declares HTTPClientError as an enum, and 1.x as a struct with `code` and
// `statusCode`. No `catch` pattern compiles against both, so this file gives the 0.x enum the
// two 1.x properties this package reads. On 1.x the struct's own properties take precedence over
// these protocol defaults.

import Foundation
import HuggingFace

protocol HTTPClientErrorFields: CustomStringConvertible {}

extension HTTPClientError: HTTPClientErrorFields {}

enum HTTPClientErrorCode {
    case requestError, responseError, decodingError, unexpectedError
}

extension HTTPClientErrorFields {
    // `description` is the one member both versions spell the same. Releases 0.11 to 0.13, the
    // only ones that reach this, format it as "Response error (Status 404): <detail>".
    var code: HTTPClientErrorCode {
        if description.hasPrefix("Response error (Status ") { return .responseError }
        if description.hasPrefix("Decoding error (Status ") { return .decodingError }
        if description.hasPrefix("Request error: ") { return .requestError }
        return .unexpectedError
    }

    var statusCode: Int? {
        guard code == .responseError || code == .decodingError,
              let open = description.range(of: "(Status "),
              let close = description.range(of: ")", range: open.upperBound..<description.endIndex)
        else { return nil }
        return Int(description[open.upperBound..<close.lowerBound])
    }
}
