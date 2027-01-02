# Build this app: Football odds practice

You are being given a finished, working web app in one HTML file. Please turn it into a phone app for me. I am not technical, so make the technical choices yourself, do not ask me to write code, and explain anything I must do in plain words.

## What to do

1. Create the project and put the two files from the end of this document in it. It already works as it is. Run it first, before changing anything.
2. Turn it into a phone-first app with four tabs at the bottom: **Matches**, **My practice bets**, **How often it is right**, **About**. All the content for them is already in the page, now in one long scroll.
3. Make it installable on an Android phone: a web app manifest, an icon (a simple football on a blue square), and full-screen display, so "Add to Home screen" works.
4. Publish it and give me the link. Keep it private, or visible only to people who have the link.
5. Test it on a 360 px wide screen before you say it is done. Use the checklist at the end.

## Rules that must not change

- **Practice only.** Sports betting is currently illegal in Ethiopia, where I live. The app takes no money. Never add deposits, payments, real betting, bookmaker links, bookmaker sign-in, adverts for betting, or advice to bet. Keep the "Practice only" notice where people see it on the first screen.
- **Never invent numbers.** Every match, chance, score, form line and accuracy figure comes from the match data file. Do not make up sample matches, do not ask an AI to predict, and do not recalculate the chances. If the data cannot be loaded, say so on the screen.
- **No promises.** Do not write "sure win", "guaranteed", "beat the bookmaker" or anything like it. In testing, the predictions did not beat the bookmakers. Keep the text that says so.
- **Keep the working parts.** Do not rewrite `outcome()` (decides if a bet won), `judge()` (compares odds) or `settle()`. They match the tested calculator exactly. Change the look and the layout, not these.
- Ask for no account, no personal details and no secret keys. None are needed.

## Where the matches come from

The chances are calculated by a separate program that is not part of this app. It writes one file, and the app only reads it. The newest version is always at this public address:

`{{LIVE}}`

- It is rebuilt four times a day. It needs no key and can be read straight from a browser. The address is already in the code as `LIVE_MATCHES`. Keep it there.
- The app loads it each time it opens. Also load it again when the person comes back to the app after an hour or more, and add a small "Refresh" button.
- If the browser is not allowed to read that address, read it on the server and pass it on. Do not keep an old copy for more than an hour.
- A starting copy is at the very end of this document. Save it beside `index.html` as `matches.json`, for when the address cannot be reached. It is long, so copy it out with a script. Never retype, shorten or "tidy" it, because a changed digit is a wrong prediction. If you cannot copy it exactly, leave it out and use the address alone.
- The app uses whichever copy is newest, and keeps the last one for when there is no internet.
- Always show when the chances were updated and how old the odds are. The code already does this.
- Nothing changes during a match. Do not add a "live" label or live scores.

What is in the file:

| Field | Meaning |
|---|---|
| `updated`, `oddsFrom` | When the chances were calculated, and how old the odds are (UTC) |
| `matches[]` | One entry per match: `date`, `kickoff` (UTC), `league`, `home`, `away` |
| `matches[].p` | Chance of home win, draw, away win (0 to 1) |
| `matches[].sel` | For each bet code: `[our chance, sharp market's chance or null]` |
| `matches[].best`, `sharp` | Best price found, and the sharp market's fair price, for home, draw, away |
| `matches[].scores`, `half` | Likeliest full-time and half-time scores with their chances |
| `matches[].form`, `meetings`, `stats` | Last five games of each team, past meetings, season averages |
| `results[]` | Finished games, used to mark predictions and practice bets right or wrong |
| `groups` | Every bet type with its codes and names |
| `list` | The bet-type buttons on the match list, and how often each kind was right |
| `names` | Full team names for short ones |
| `accuracy`, `calibration` | How often the predictions were right on past matches |
| `log` | The automatic practice bets and their results |

## The screens

- **Matches:** day buttons, then bet-type buttons, then the list. Each match shows its single likeliest outcome and the chance in percent. Finished matches show the score and "Right" or "Wrong". Tapping a match opens form, past meetings, season averages and every bet type with our fair odds. The person can type the odds they see and save a practice bet.
- **My practice bets:** saved bets, settled automatically from `results`. Each counts as 1 unit, with no money. They are saved on the phone only.
- **How often it is right:** the accuracy table, the 65% chart and the automatic practice bets' results.
- **About:** the practice-only notice, how the chances are made (team ratings from past results and shots, combined with market odds, tested on past seasons), and when the data was last updated.

Style: blue and white like a sports report, large readable text, light and dark mode, buttons at least 44 px high. Times are shown in the phone's own time zone.

## Check before you finish

- The matches load, and the "Updated" time is shown.
- Changing the day and the bet type changes the list.
- Tapping a match opens its details, and no part of the page scrolls sideways at 360 px.
- Typing odds shows "Above fair", "About fair", "Below fair", "Market disagrees" or "Can't confirm".
- A saved practice bet is still there after closing and reopening the app.
- With no internet, the last saved matches still show.
- The practice-only notice is visible on the first screen.

## The app code

Save this as `index.html`. The match file follows it.

