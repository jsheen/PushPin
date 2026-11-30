# What the phone shows

Screens from the web version of PushPin (ntfy push → card server pages) at iPhone width. The pages
are real screenshots of the card server; the lock screen is a mockup built from a real push sent on
November 13, 2026. The flow is: Push -> Pin (which happens just by clicking the push) -> Read (which has papier-mâché mode).

## 1. A push arrives

The PushPin icon, the headline as the title and the abstract as the body.

<img src="screens/push-notification.png" width="300" alt="Lock screen with a PushPin notification">

*Mockup: how iOS draws a notification depends on the ntfy app and the phone's settings.*

## 2. Pinning the push

Tapping a push opens `/p/<push_id>`, which records the open (the click the model learns from) and
shows the article pinned on top of the reader's profile. **Read** opens it on nytimes.com. Below
are **Pinned** (tapped but not read yet), **Read** with the count, daily streak and
the day's pictures (section 3). This sample reader, set up on a copy of the
database, has read 6 of the 10 pushes they opened that day.

<img src="screens/push-tapped.png" width="300" alt="Pinning a push: the pinned article with a Read button, then the reader's profile">

## 3. The demo profile

`/demo` is a made-up reader's profile, as if they'd just tapped today's push: 63 reads over
18 days with invented titles and abstracts, Pinned and Read. Its buttons only change
the page, and it stores nothing. A profile is only ever seen by its reader; there's no public page.

<img src="screens/demo-owner.png" width="300" alt="Demo profile: today's pinned push with Read, Pinned, Read with Today's read 2 of 3 and a grid of daily word art (newest first)">

With **Papier-mâché** on, the first 3 articles read each day (whenever they were pinned) make that
day's word art: a common symbol or a dinosaur, taking turns, the same shape for everyone that day,
written in the articles' titles and abstracts. It fills in 1/3, 2/3, then it's finished; later
reads are listed but don't change it, and × on a read article takes it out. **Today's read** is on
top (Today's read · 2 of 3), then past days, newest first. Today's unread part stays hidden; a past day that
stopped short shows the rest as a grey outline (Oct 19 · 2/3). With Papier-mâché off, Read is just
two lists, Today's read and Past reads, most recently read first.

<img src="screens/demo-owner-list.png" width="300" alt="Demo profile with Papier-mâché off: Today's read and Past reads as plain lists, most recently read first">

*Papier-mâché off.*

## 4. Sharing a picture

Tapping a picture makes it a sticker: the words on a white die-cut of the shape, with the pin in the
corner, as a PNG that looks the same in any chat. **Share** opens the share sheet, **Copy** copies
the image, and **Save** saves it (on a phone, through the share sheet's Save Image, into Photos). As you can see, the sticker is a cute, little e.e. cummings-esque / ascii word art / concrete poetry image that hopefully will encourage readers to engage with articles. An unfinished past day is the whole die-cut, blank where it wasn't read; today's shows only the part read so far.

<img src="screens/share-sheet.png" width="300" alt="Share sheet: the snowman sticker with Share, Copy and Save">
<img src="screens/sticker-brontosaurus.png" width="300" alt="Brontosaurus sticker made of the day's articles">

*A finished day.*

<img src="screens/sticker-unfinished.png" width="300" alt="Oct 19 sticker, 2 of 3 read: words in part of the shape, the rest blank die-cut">

*An unfinished past day (Oct 19, 2 of 3).*

<img src="screens/sticker-today.png" width="300" alt="Today's sticker, 2 of 3 read: only the part read so far">

*Today so far (2 of 3).*

## Before the first push: the welcome page

The welcome push opens `/start`, a short page about PushPin that links on to the profile. (Its
screenshot, of the old page with the Light / Medium / Heavy choice, was removed with the choice.)

## Regenerating these

Run a card server on a copy of the database, so a screenshot doesn't record a real open, and drive
headless Chrome over the DevTools protocol: device metrics 390 × 844 at 2x with `mobile: true`, dark
mode. For the share sheet, stub `navigator.canShare` and `navigator.share` (headless Chrome hides the
button without them) and click a `.papier button.dino`; the sticker is the dialog `<img>`'s data URL.
