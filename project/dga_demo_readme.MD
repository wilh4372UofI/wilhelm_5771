### dga_demo
To facilitate reproducibility and demonstrate the operational applicability of our research, we developed a containerized FastAPI application that allows users to submit domain strings for classification through a simple web interface or REST API. The Docker container includes the trained fused Bi-LSTM model, fitted preprocessing components, classification threshold, and required software dependencies. The application performs inference using a CPU, eliminating the requirement for specialized GPU hardware or access to the original training dataset. This allows users to evaluate previously unseen domain strings without retraining the model or executing the research notebook.

### Instructions
Download the dga_demo.zip file from github at: https://github.com/wilh4372UofI/wilhelm_5771/blob/main/project/DGA_Docker_Demo.zip
Extract its contents
These instructions assume you have docker installed on your endpoint.  If you do not, go get it and install it.
Run a powershell prompt or bash shell
Navigate to the extracted directory
**Run:** docker build -t dga_demo .
**Run:** docker run --pull=never --rm -p 127.0.0.1:8000:8000 dga_demo
Open a web browser and navigate to: http://127.0.0.1:8000/
