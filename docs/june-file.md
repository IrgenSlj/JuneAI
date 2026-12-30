# The `.june` file

*Designed 2026-12-23. Built but for `files`: `carry.rs` in the daemon, for the commands and the
window, and `talk/carry.rs` in the desk. The founder decided what it may hold; the rest is this page's proposal. The steps are in the [plan](../PLAN.md).*

One file that carries June to another computer, to a backup or to a friend. Whoever makes it
ticks what goes in, and whoever opens it ticks what comes out. A person does so in a window, an
agent with the same words on the command line.

## Parts

| Part | Holds | Lock | Ticked at first |
| --- | --- | --- | --- |
| `setup` | the last model chosen, with its provider's name, and June's settings | no | yes |
| `skills` | the person's skills, on or off; later `routines/`. June's own nodes go only once changed | no | yes |
| `memories` | `me/`, `notes/`, `habits/`, `reminders/` | yes | no |
| `conversations` | `threads/`, `journals/` | yes | no |
| `files` | `data/`: copies from calendars, mail and the like | yes | no |

- **Never in it:** keys and tokens, the path of the vault, the computer's name, receipts and salts
  (they prove what *this* June sent), locks, `.june/`. A setting goes in only if it is on a list, so
  a new one stays out until someone adds it.
- June looks for keys and for paths of this computer in what goes in, and makes no file that holds
  one: she names the file and the line. She knows the common beginnings of keys, not every secret.
  Memories may name a path, as they go only under the lock.
- Before writing, the window names each setting and skill that goes in, and a skill's text can be
  read: a person may have written something private in a skill.
- That June gets to know the person goes in only when it is switched off. So the wish moves along,
  and no file can switch it on.
- One private part locks the whole file. A friend's copy and a backup are two files.

## The container

The shape shared with the owner's other products: a plain zip without compression. `mimetype` comes
first, then `manifest.json` (kind, `formatVersion`, `minReader`, each part with its files, sizes and
digests), then the files as they lie in the vault. Same content, same bytes. A reader checks names
and versions, then writes the file again from what it read and compares every byte, before it writes
anything here; otherwise it refuses the file with a sentence. The most is 64 MB and 4,096 files.

**The lock** is [age, version 1](https://c2sp.org/age), with a pass phrase: the zip is encrypted as a
whole, so even the names of the notes are hidden. It is a published format with a public set of test
files, and other programs open it, so a person is never tied to June. `ring`, which June's
connections use already, brings ChaCha20-Poly1305, HKDF and HMAC; scrypt, which makes guessing a
phrase slow, is June's own (`carry/scrypt.rs`, and `romix.rs` in the core). June locks with 2^18 steps, 256 MB for a moment,
and opens a file that asks for up to 2^20. A phrase has at least 12 characters. There is no way back
from a lost one, and June says so when it writes the file.

## Opening one

1. June reads the manifest and shows the parts. Nothing is written yet.
2. The person ticks parts, and for conversations picks **whole** or **compact**.
3. June shows what will happen: so many new, so many already here, so many that differ.
4. All of it arrives or none of it. The result has an "Undo".

| What meets what | Rule |
| --- | --- |
| Setting | The one here stays, unless the person ticks "use the file's". |
| Note with the same name | Same text: nothing to do. Another text: both stay, the new one named "(from file)". |
| Habit line, reminder, fact in `me/` | Same line: once. Otherwise added. A ticked reminder and an open one are the same. One whose time has passed comes in as told. |
| Conversation | By its ID: the same one or a shorter one is left alone, a longer one replaces its own beginning, and one that parted ways comes in beside it, named "(from file)". Its new ID is made from the place where it parted, so a second import finds it, and its branches follow it. |
| Something erased here | Stays erased (`erasures.json`), with every branch that grew from it, and June says how many it left out. |
| Skill, routine | Arrives **switched off**, in `skills-off/`, where June loads nothing. It is text that steers June, so the person reads it before they switch it on, in the window or by moving its folder to `skills/`. The window's switch refuses one that June could not use. Beside another of its name it is called "(from file)". |

A fact in `me/` that comes from a file ends with "(from file)" and never counts as the person's own
word: June does not use it until they take the mark away, or tell her the same again.

A conversation that holds something like a key stays out, and one whose page June cannot read; both
are named. The rest goes.

**Compact** keeps, per conversation, its title, its days and its summary, and drops the words and
the journal. Code does it, from what is there; the whole one may follow later. June writes no
summaries yet, so today it is title and days. For a conversation without a summary June offers to
write one with the model in use, and says how many and what it costs; otherwise title and days stay.

## By command

```
june export FILE [--parts setup,skills,memories,conversations] [--lock]     set-up and skills, if nothing is said
june import FILE [--parts ...] [--use-settings] [--compact] [--dry-run]
```

`--dry-run` prints step 3 as JSON. The phrase is asked in the terminal or read from standard input,
never taken as an argument, where other programs can see it. June's own model may prepare an export
or an import, but the person presses the button: both cross the edge of the vault.

## Steps

1. **J1, without a lock.** Done.
2. **J2, the window.** Done. It is in the settings. The window reads and writes the file
   and hands June its bytes, so June opens no path she is told. A file is dropped on the window or
   found in the downloads; a box to choose one would need another package. A file opens only as it
   was shown: if it or the vault changed meanwhile, June asks to look again. The "Undo" leaves what
   was changed since and names it; it lasts until the window closes.
3. **J3, the lock and the private parts.** Done, by command and in the window: the public age test
   files pass, every rule of the table has a test, and random vaults merge twice as once. In the
   window the phrase is typed twice to make a file and once to open one. It goes to June in the body
   of a call, never in an address, and is kept nowhere but beside an open file until that is opened or
   put away. No file changes a conversation in which June is at work. The "Undo" gives back what a
   file changed; what went on since stays, a conversation always whole.

Open: `files` waits until June keeps copies in `data/`.

**Decided (founder, 2026-12-23):** we write scrypt ourselves. It ships only as long as it gives the published values of [RFC 7914](https://www.rfc-editor.org/rfc/rfc7914) and
opens and refuses every scrypt file of the public age test set as that set says.
