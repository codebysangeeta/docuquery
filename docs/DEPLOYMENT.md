# Deploying DocuQuery for free

The app runs on [Streamlit Community Cloud](https://streamlit.io/cloud), which deploys from a GitHub
repository.

**Why not Hugging Face Spaces?** As of December 2026, Spaces no longer offers a Streamlit SDK, and
creating a Docker Space needs a paid plan
([Spaces overview](https://huggingface.co/docs/hub/spaces-overview)).

## 1. Push the code to GitHub

Create an empty repository named `docuquery` at <https://github.com/new>, without a README. Then, in
the project folder:

```bash
git init -b main
git add .
git status          # check that .env is NOT in the list
git commit -m "Add DocuQuery"
git remote add origin https://github.com/YOUR-USERNAME/docuquery.git
git push -u origin main
```

If git asks for a password, use a [personal access token](https://github.com/settings/tokens) with the
`repo` and `workflow` scopes. The **Actions** tab then shows the tests running.

## 2. Create the app

1. Sign in at <https://share.streamlit.io> with GitHub and choose **Create app**, then
   **Yup, I have an app**.
2. Select your repository, branch `main`, and main file `app.py`. Choose an app URL if you like.
3. Open **Advanced settings** and set the Python version to **3.11**. This matters: the pinned PyTorch
   build only installs on 3.11.
4. In **Secrets**, add your key, with the quotes:

   ```toml
   GEMINI_API_KEY = "your-key"
   ```

5. Choose **Save**, then deploy. The first build takes several minutes.

## 3. Check it

Choose **Use sample documents** and ask "What are the six CSF Functions?". The line under the answer
should name the Gemini model. If it says "Extractive fallback", the notice above it explains why.

To read the build and app logs, open the app while signed in and choose **Manage app** in the
lower-right corner. You can change secrets later in the app's settings.

## Good to know

- **Updates:** every push to `main` redeploys the app.
- **Sleep:** after 12 hours without visitors the app sleeps. Anyone can wake it with one click.
- **Memory:** the app peaked at about 835 MB on a Mac with the sample documents. Streamlit gives each app
  between 690 MB and 2.7 GB. If the logs show it running out, set `USE_RERANKER = "false"` in Secrets.
- **Shared quota:** all visitors use your free Gemini quota. When it runs out, the app shows matching
  passages instead of written answers.
