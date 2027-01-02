# amritamdas.com

The website of Amritam Das. GitHub builds it from the files in this repository: a change on the branch `main` is live after about a minute. Nothing has to be installed.

## Where to change what

| To change | Open |
|---|---|
| News | [`_data/news.yml`](_data/news.yml), newest on top, in English and Dutch |
| A paper, a thesis, a prize | [`_data/publications.yml`](_data/publications.yml) |
| A team member; somebody graduates | [`_data/team.yml`](_data/team.yml) |
| A grant | [`_data/grants.yml`](_data/grants.yml) |
| A partner or its logo | [`_data/partners.yml`](_data/partners.yml) |
| The diagram: names, small lines, links between theory and application | [`_data/blocks.yml`](_data/blocks.yml) |
| The text of a block | [`_includes/blocks/`](_includes/blocks), one file per block |
| The claim and the four guarantees | [`_includes/manifesto.html`](_includes/manifesto.html) |
| The four corners of the opening | [`_data/opening.yml`](_data/opening.yml) |
| The roles beside the portrait, the career drawing | [`_data/career.yml`](_data/career.yml) |
| Name, role, email, links in the footer, names of the sections | [`_data/profile.yml`](_data/profile.yml) |
| The portrait | `assets/images/profile-amritam.jpeg` |
| Colors, light and dark | [`assets/css/colors.css`](assets/css/colors.css) |
| The font | [`assets/css/fonts.css`](assets/css/fonts.css) |

Every list begins with a short explanation and an empty example to copy.

## English and Dutch

The website exists twice, from the same files: in English at amritamdas.com and in Dutch at amritamdas.com/nl/. The switch `NL` or `EN` in the header leads from one to the other. English is the default.

- **In a list** the Dutch stands directly below the English, or beside it, with `_nl` after the name: `news:` and `news_nl:`, `title:` and `title_nl:`. Where the Dutch is left out, the Dutch page shows the English.
- **In a section or a block** both stand side by side: `{% if en %}English{% else %}Nederlands{% endif %}`. Change both.
- **In a drawing** (`assets/js/`) they stand as `words('fuel tank', 'brandstoftank')`.
- Words that return in the lists, such as "MSc thesis" and the months of the news, are put into Dutch by [`_data/dutch.yml`](_data/dutch.yml). A new paper or a new thesis therefore needs no Dutch.
- Titles of papers and theses, prizes, and names of labs and grants stay in English. `&shy;` in a long Dutch word marks where it may break.

## Make a change in the browser

1. Open the file on github.com and click the pencil.
2. Change the text. Keep the spaces at the beginning of the lines: in the lists they have a meaning.
3. Click "Commit changes".
4. Reload the website after about a minute.

If something is wrong in a list, GitHub sends an email that the build failed, and the website stays as it was. The name of a missing file `STOP-...` in the message says what is wrong, for example `STOP-unknown-block-in-publications.yml`.

## Four examples

**A new paper.** Copy the example on top of `_data/publications.yml`, fill it in, and put it at its place in the list, newest first. The line `blocks:` decides which blocks of the research programme show it. A new coauthor appears in the network automatically.

**A student graduates.** In `_data/team.yml`, move the lines of the student from `now:` to the top of `graduated:`, and change `topic`, `role` and `link` to those of the thesis.

**A picture of a team member.** Put a square picture (176 pixels or more, the head near the upper edge) in `assets/images/team/`, and add `photo: name.webp` to the person in `_data/team.yml`. Without this line the icon of the degree stands alone. The pictures have no background of their own. Photographs of Javi, Julius and Shiyuan: Vincent van den Hoogen, for TU/e.

**A new partner.** Put the logo in `assets/logos/`, describe it in `_data/partners.yml`, and add its name to `partners:` of the block in `_data/blocks.yml`. The logo then stands in the diagram and in the block.

## How the source is arranged

```
index.html        the page in English
nl/index.html     the same page in Dutch
_layouts/         page.html, the order of the sections, for both
_data/            the lists: news, papers, team, grants, partners, blocks, career
_includes/        the sections, one file each
  blocks/         the ten theory and application blocks
  parts/          pieces that are used more than once: logos, stamps, links, one paper
  icons/          symbols of the blocks, of the kinds of papers, of the links
  equations/      the three equations of the first block
assets/css/       the looks, one file per section
assets/js/        the behavior, one file per section
  drawings/       the moving drawings, one file per block; kit.js is shared
assets/fonts/     Helvetica (TeX Gyre Heros) and its license
assets/images/    portrait and figures; team/ has the small pictures of the team
assets/logos/     logos and coins; "on-light" stands on a light ground, "on-dark" on a dark ground
archive/          the earlier website and its tools; not part of the website
```

## See a change before it is live

Make the change on a branch, or run the website on a computer with Ruby:

```
bundle install
bundle exec jekyll serve
```

and open http://localhost:4000.
