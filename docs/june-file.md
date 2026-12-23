# The `.june` file

*Designed 2026-12-23, not built. The founder decided what it may hold; the rest is this page's
proposal. The steps are in the [plan](../PLAN.md).*

One file that carries June to another computer, to a backup or to a friend. Whoever makes it
ticks what goes in, and whoever opens it ticks what comes out. A person does so in a window, an
agent with the same words on the command line.

## Parts

| Part | Holds | Lock | Ticked at first |
| --- | --- | --- | --- |
| `setup` | the last model chosen, June's settings, the names of the providers in use | no | yes |
| `skills` | `skills/`, `routines/` | no | yes |
| `memories` | `me/`, `notes/`, `habits/`, `reminders/` | yes | no |
| `conversations` | `threads/`, `journals/` | yes | no |
| `files` | `data/`: copies from calendars, mail and the like | yes | no |

- **Never in it:** keys and tokens, the path of the vault, the computer's name, receipts and salts
  (they prove what *this* June sent), locks, `.june/`. A setting goes in only if it is on a list, so
  a new one stays out until someone adds it.
- Before writing, the window shows each part with its count and size, and a skill's text can be
  read: a person may have written something private in a skill.
- One private part locks the whole file. A friend's copy and a backup are two files.

## The container

The shape shared with the owner's other products: a plain zip without compression. `mimetype` comes
first, then `manifest.json` (kind, `formatVersion`, `minReader`, each part with its files, sizes and
digests), then the files as they lie in the vault. Same content, same bytes. A reader checks names,
sizes and digests before it writes anything, and refuses the file with a sentence.

**The lock** is [age, version 1](https://c2sp.org/age), with a pass phrase: the zip is encrypted as a
whole, so even the names of the notes are hidden. It is a published format with a public set of test
files, and other programs open it, so a person is never tied to June. June has all its pieces but
one: `ring` brings ChaCha20-Poly1305, HKDF and HMAC; scrypt, which makes guessing a phrase slow, is
missing. June limits the work a file may ask for before it starts. There is no way back from a lost
phrase, and the window says so before it writes.

## Opening one

1. June reads the manifest and shows the parts. Nothing is written yet.
2. The person ticks parts, and for conversations picks **whole** or **compact**.
3. June shows what will happen: so many new, so many already here, so many that differ.
4. All of it arrives or none of it. The result has an "Undo".

| What meets what | Rule |
| --- | --- |
| Setting | The one here stays, unless the person ticks "use the file's". |
| Note with the same name | Same text: nothing to do. Another text: both stay, the new one named "(from file)". |
| Habit line, reminder | Same line: once. Otherwise added. A reminder whose time has passed comes in as told. |
| Conversation | By its ID: the same one is left alone, a longer one replaces its own beginning, one that parted ways comes in under a new ID. |
| Something erased here | Stays erased (`erasures.json`), and June says how many it left out. |
| Skill, routine | Arrives **switched off**. It is text that steers June, so the person reads it and switches it on. |

What comes from a file is marked as imported. A memory from it never counts as the person's own
word until the person confirms it.

**Compact** keeps, per conversation, its title, its days and its summary, and drops the words and
the journal. Code does it, from what is there. For a conversation without a summary June offers to
write one with the model in use, and says how many and what it costs; otherwise title and days stay.

## By command

```
june export FILE [--parts setup,skills,...]     setup and skills, if nothing is said
june import FILE [--parts ...] [--compact] [--dry-run]
```

`--dry-run` prints step 3 as JSON. The phrase is asked in the terminal or read from standard input,
never taken as an argument, where other programs can see it. June's own model may prepare an export
or an import, but the person presses the button: both cross the edge of the vault.

## Steps

1. **J1, without a lock.** Container, `setup` and `skills`, both commands. *Done when* a set-up
   moves to an empty vault and back with the same bytes; a file with a key, a path or an unlisted
   setting cannot be made; torn, newer and hostile files are refused; skills arrive switched off.
2. **J2, the window.** *Done when* the first-day trial exports and imports without a terminal.
3. **J3, the lock and the private parts,** after F5, when the shape of `me/` is settled. *Done when*
   the public age test files pass, every rule of the table has a test, and random pairs of vaults
   merge twice with the same result as once.

**Decided (founder, 2026-12-23):** we write scrypt ourselves, about 150 lines by estimate. It ships
only when it gives the published values of [RFC 7914](https://www.rfc-editor.org/rfc/rfc7914) and
opens and refuses every scrypt file of the public age test set as that set says.
