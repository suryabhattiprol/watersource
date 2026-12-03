# Watersource screen recording guide

Goal: one screen recording that matches `docs/voiceover-script.md`. The video must be 3 minutes or less (the script is about 2 minutes 30 seconds). Do a practice run first.

## Setup

1. Open a fresh Chrome window (or a new Chrome profile with no bookmarks bar, no extensions icons and no personal tabs). Close every other tab.
2. Window size 1440x900 (or 1920x1080). Browser zoom 100 percent (Command+0).
3. Turn on Do Not Disturb (Focus) so no notifications appear. Quit Messages, Mail, Slack and anything else that pops up. Hide the Dock (Command+Option+D) and keep the menu bar clean.
4. Open https://watersource-ecru.vercel.app and wait until the data badge finishes loading and map tiles are drawn.
5. Reload between practice runs so the map starts at the world view with Failure risk off.

## Scenes (match the timestamps in the script)

| Time | Do this | Pause |
| --- | --- | --- |
| 0:00 Scene 1 | Show the world map, do not click. Move the mouse slowly over the map or leave it still. | Hold the full 25 seconds while you read the problem. |
| 0:25 Scene 2 | Click the **Failure risk** button. Scroll or zoom out slightly so colored and grey hollow dots are both visible. | Pause 2 seconds after the layer appears. |
| 0:55 Scene 3 | Zoom to Nigeria (scroll wheel or search), find **Okene** (Kogi State) and click it. In the panel, scroll slowly past the risk percent (55%), the Weak confidence badge and the three factors. | Pause on the risk number and on the factor list. |
| 1:20 Scene 4 | In the same panel open the **What-if** form and change management and technology, then show the changed estimate. Click the **Repair priority** tab, show the 50 rows, then click row 1 so the map flies to it. | Pause 2 seconds on the changed estimate and on the table. |
| 1:45 Scene 5 | Click the **Methodology** tab. Scroll slowly past the summary callout, the model comparison table and the calibration plot. | Pause on the table and on the calibration plot. |
| 2:10 Scene 6 | Scroll back to the model comparison table. Point the cursor at the LightGBM row (0.673) and the leave-one-country-out column (0.518). Then show the shortcut ablation table. | Pause 3 seconds on the LightGBM row. |
| 2:30 Scene 7 | Click back to the map tab. Leave the world view on screen for the closing lines. | Hold until you finish, then 2 seconds of silence. |

If the Okene point looks different from the script (the score can shift if the data is rebuilt), pick any other scored point in Nigeria and say the number you see.

## What to avoid

- Personal tabs, bookmarks, profile names, notification banners, or other apps in the frame.
- Typing real personal data into the Add water point form (do not open it).
- Fast scrolling or rapid clicking; move slowly so viewers can read.
- Claims that are not on screen. Read the script as written.

## Recording on macOS

1. Press Shift+Command+5, choose **Record Selected Portion** (drag over the browser window) or **Record Entire Screen**, then open **Options**.
2. Under **Microphone** pick your headset or built-in microphone. Set **Save to** to Desktop. Leave **Show Mouse Clicks** on.
3. Click **Record**, wait 3 seconds, start speaking. Stop with the stop button in the menu bar (or Control+Command+Esc).
4. Alternative: QuickTime Player, File, **New Screen Recording**, click the arrow next to the record button, choose the microphone, then record.
5. Record in a quiet room. Do a 10 second test and play it back to check volume.

## Trim and export

1. Open the recording in QuickTime Player, Edit, **Trim** (Command+T), drag the yellow handles to cut the lead-in and tail, click **Trim**.
2. File, Export As, **1080p**. QuickTime saves an H.264 `.mov` file, which YouTube accepts. If you want a true `.mp4`, open the file in iMovie and use File, Share, File, then export at 1080p.
3. Check the final length in the Finder info panel: it must be 3 minutes or less.

## Upload and submit

1. Go to youtube.com, sign in, click Create, **Upload video**, pick the file.
2. Title: "Watersource demo". Set audience to **No, it's not made for kids**. Set visibility to **Unlisted** or **Public** (not Private, or judges cannot watch it).
3. Wait until processing finishes, then copy the video link.
4. In your Arbiter Hacks V1 submission on Devpost, paste the link into the video field, along with the live URL (https://watersource-ecru.vercel.app) and the repository (https://github.com/suryabhattiprol/watersource). Open the link in a signed-out window to confirm it plays.
5. Reminder: the deadline is Dec 20 2026, 11pm CST.
