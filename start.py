import uvicorn

from main import app, artifacts_exist, train_and_save_model

if __name__ == "__main__":
    if not artifacts_exist():
        print("Saved artifacts not found. Training first...")
        train_and_save_model()
    else:
        print("Found saved model and metrics. Skipping training.")

    print("API docs: http://127.0.0.1:8080/docs")
    uvicorn.run(app, host="0.0.0.0", port=8080)
