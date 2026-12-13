# Putting this project on GitHub (submission requirement)

## Option 1: GitHub website, no command line

1. Sign in at https://github.com, click **New repository**, name it `robolog-agent`, set it to **Public**,
   and do **not** add a README (this repo already has one). Click **Create repository**.
2. On the new repository page click **uploading an existing file**.
3. Unzip `robolog-agent.zip` on your laptop, open the `robolog-agent` folder, select **everything inside it**
   (including the hidden `.gitignore`) and drag it into the browser. Click **Commit changes**.
4. Replace `YOUR_GITHUB_USERNAME` in `README.md` and in the first notebook cell with your username
   (edit on GitHub with the pencil icon). The *Open in Colab* badge then works.

## Option 2: command line (Git installed on your laptop)

```bash
unzip robolog-agent.zip && cd robolog-agent
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/robolog-agent.git
git branch -M main
git push -u origin main          # the zip already contains an initial commit
```

When asked for a password, use a personal access token (https://github.com/settings/tokens), not your account password.

## After running the experiments in Colab

Either enable the last notebook cell (`PUSH = True`, with `GITHUB_TOKEN` saved in Colab Secrets) or download
`robolog_results.zip` and upload the `results/` folder through the website. Then paste `results/RESULTS.md`
into the *Results* section of `README.md` and add screenshots of the Gradio app to `docs/screenshots/`.

## Never commit

API keys, tokens, `.llm_cache/` or the `data/` folder. `.gitignore` already excludes them.
