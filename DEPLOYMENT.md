# Deployment Plan for SignLangRecWeb1

This document outlines the steps to deploy the Sign Language Recognition web application to Firebase Hosting.

## Prerequisites

1.  **Firebase CLI**: Ensure the Firebase CLI is installed and you are logged in.
    ```bash
    npm install -g firebase-tools
    firebase login
    ```
2.  **Project Initialization**: The project is already initialized with Firebase (`firebase.json` and `.firebaserc` exist).

## Build Process

The application is configured as a static export (in `next.config.ts`), which is suitable for Firebase Hosting.

1.  **Build the Application**:
    This process compiles the Next.js application and generates static HTML/CSS/JS files in the `out/` directory.
    ```bash
    npm run build
    ```

## Deployment

1.  **Deploy to Firebase Hosting**:
    This command uploads the contents of the `out/` directory to Firebase.
    ```bash
    firebase deploy --only hosting
    ```

## Verification

1.  **Check the URL**:
    After deployment, Firebase will provide a hosting URL (e.g., `https://signlangrecweb1.web.app`).
2.  **Test Functionality**:
    *   Open the URL on a device with a camera.
    *   Allow camera access.
    *   Verify that the models load (MediaPipe and TFJS).
    *   Test prediction with hand signs.

## Troubleshooting

*   **Model Loading Errors**: If the model fails to load (404), ensure that the `public/model/` directory was correctly copied to `out/model/` during the build. Next.js static export automatically handles this for the `public` folder.
*   **WASM Errors**: If MediaPipe fails, check the content security policy or network issues accessing the CDN for WASM files.
