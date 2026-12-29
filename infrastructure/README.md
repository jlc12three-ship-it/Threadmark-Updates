# Threadmark 11 Windows release procedure

## Baseline and recovery

The preserved/10.4-pre-reset branch contains the original signed notices and both release packages. The archive for 10.3 includes the application Git history. recover.py verifies both archive hashes, the source commit and the installed source file hashes against the 10.4 manifest. The historical online and standalone setups remain in the owner's saved files. The 10.5 performance proposal is excluded.

## Layout

The default per-user program directory is %LOCALAPPDATA%\Programs\Oddworks\Threadmark. The desktop and Start menu shortcuts use its Threadmark.exe. The original runtime and application in App are the recovery copy. The local maintenance copy is %LOCALAPPDATA%\Oddworks\Threadmark\Repair. The selected installation folder can be different. The setup protects existing unrelated content.

The existing workspace remains %LOCALAPPDATA%\Threadmark-7.3-Preview unless THREADMARK_HOME or the earlier TURNNOTE_HOME chooses another location. Protect the entire workspace including threadmark.sqlite3, earlier turnnote.sqlite3, projects, models, settings, and the update state. Back up the closed workspace and any original recordings stored elsewhere before removing a legacy installation. Neither setup nor the uninstaller migrates or erases earlier workspace folders. The existing local queue, voice pipeline and saved project formats are unchanged.

## Release checks

Use a hosted Windows runner with disposable synthetic data. Test the actual packaged Python and application, all mandatory models and the FFmpeg runtime, real shortcut creation, repair and removal. Keep build tools, keys, staging directories and user data out of the setup. Never sign a candidate when its integrity or Windows smoke checks fail. Only the approved feed signer on main handles production signing credentials. Validate the released executable, its checksum and the signed channel before directing anyone to install it.

A failed update must leave the last working version runnable. Restore chooses the previous build and blocks the failed version. The Logs button opens local operation logs with no transcript text or recording paths. If the original app files are damaged, Repair uses the locally retained setup. Keep the verified full installer available for offline recovery.