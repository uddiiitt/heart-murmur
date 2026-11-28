# Deploy the heart murmur demo

For an instructor link, use [Streamlit Community Cloud](https://share.streamlit.io/) with a GitHub repository. For a classroom presentation on this Mac, run the local demo from VS Code or use Launch Demo.command.

1. Extract heart-murmur-streamlit.zip. Put its contents at the root of a GitHub repository. Keep your repository private if your submission rules require it.
2. Sign in to Streamlit Community Cloud and connect the GitHub account that administers the repository.
3. Choose **Create app**, select the repository and its branch, and enter **app.py** as the main file. In **Advanced settings**, select Python **3.12**.
4. Deploy. Open the resulting link using the instructor's intended access setting and run one example. Manage private viewing access through Streamlit if the demo is private.

The package runs inference on three feature vectors derived from held-out CirCor records, one per reference class. It includes the saved model, aggregate study results, and dataset attribution. The hosted demo offers example selection with file uploads disabled. The complete local project offers WAV uploads and reproducible training. Never upload the project folder, virtual environment, raw recordings, or patient split files to the demo repository.

[Official deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
