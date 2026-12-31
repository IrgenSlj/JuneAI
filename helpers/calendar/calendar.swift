// June's calendar helper: reads the appointments of the next seven days from
// the Mac's calendar and writes them, as JSON, to the file its first argument
// names. It changes nothing, keeps nothing else and sends nothing.
//
// It is a program of its own because macOS gives the right to read a calendar
// to one app, by what that app is made of. June changes often; this does not.
import EventKit
import Foundation

guard let out = CommandLine.arguments.dropFirst().first else { exit(2) }

func finish(_ answer: [String: Any]) -> Never {
    guard let told = try? JSONSerialization.data(withJSONObject: answer) else { exit(1) }
    // Made for the person alone, then named: June never finds half of it.
    let half = out + ".half"
    let rights: [FileAttributeKey: Any] = [.posixPermissions: 0o600]
    let made = FileManager.default.createFile(atPath: half, contents: told, attributes: rights)
    exit(made && rename(half, out) == 0 ? 0 : 1)
}

let store = EKEventStore()
store.requestFullAccessToEvents { granted, _ in
    guard granted else { finish(["allowed": false]) }
    let from = Calendar.current.startOfDay(for: Date())
    let to = Calendar.current.date(byAdding: .day, value: 7, to: from)!
    let minute = DateFormatter()
    minute.locale = Locale(identifier: "en_US_POSIX")
    minute.calendar = Calendar(identifier: .gregorian)
    minute.dateFormat = "yyyy-MM-dd HH:mm"
    let week = store.predicateForEvents(withStart: from, end: to, calendars: nil)
    let events = store.events(matching: week).map { event -> [String: Any] in
        ["from": minute.string(from: event.startDate), "to": minute.string(from: event.endDate),
         "allDay": event.isAllDay, "text": event.title ?? ""]
    }
    finish(["allowed": true, "events": events])
}
// The person may take their time over the system's question.
RunLoop.main.run(until: Date(timeIntervalSinceNow: 110))
finish(["unanswered": true])
