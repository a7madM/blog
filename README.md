# ahmdmgdi.dev

Source for my personal site and blog, built with [Hugo](https://gohugo.io) (theme: [PaperMod](https://github.com/adityatelange/hugo-PaperMod)) and self-hosted.

## Local development

```sh
hugo server -D
```

Open http://localhost:1313. The `-D` flag also renders draft posts.

## Writing a post

Add a markdown file under `content/posts/` with front matter (`title`, `date`, `draft`, `tags`), then deploy.

Posts with `draft: true` are never built into the production site.

## Structure

- `content/posts/` — blog posts
- `content/about.md` — the about page
- `static/images/` — post cover images and other static assets
- `themes/PaperMod/` — theme, added as a git submodule
- `netlify.toml` — forwards the old domain, magdi.work, to the new one

## Deployment

`./deploy.sh` (local only, not in this repo) builds the site and ships it to the server. Pushing to `main` does not publish to ahmdmgdi.dev; it only updates the redirect from magdi.work on Netlify.
