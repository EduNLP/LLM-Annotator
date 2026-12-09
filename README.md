# LLM Annotator

## Overview
LLM Annotator is a powerful framework for **automated data annotation** using state-of-the-art **Large Language Models (LLMs)**. This tool allows users to leverage **OpenAI GPT models (GPT-4o, GPT-5 nano/mini, GPT-5.1, GPT-5.2), Claude 3.7 Sonnet, and Google Gemini** for labeling and processing textual data efficiently. 

## Features
- Supports **multiple LLMs** for flexible annotation. Pass any of these names in `model_list`:
  - OpenAI: `gpt-4o`, `gpt-5-nano`, `gpt-5-mini`, `gpt-5.1`, `gpt-5.2`
  - Anthropic: `claude-3-7` (Claude 3.7 Sonnet)
  - Google Gemini: `gemini-2.5-flash-lite`, `gemini-2.5-flash`, `gemini-2.5-pro`, `gemini-3-flash-preview`, `gemini-3-pro-preview`
- **Video input for Gemini**: optionally attach per-utterance video clips to Gemini requests (see [Video input](#video-input-gemini-only)).
- **Modular pipeline architecture**, allowing customizable annotation workflows.
- **Batch Processing**.

## Setup
### 0. Create a conda runtime enviornment
```bash
conda create -n llm_annotator python=3.10
conda activate llm_annotator
```

### 1. Clone the Repository
```bash
git clone https://github.com/EduNLP/LLM-Annotator.git
cd LLM-Annotator
```

### 2. Install Dependencies
Install the package in editable mode:
```bash
pip install -e .
```
The Gemini models also need the Google client library, which is not installed by default:
```bash
pip install google-generativeai
```

### 3. Set Up API Keys
LLM Annotator requires API keys for the LLMs. Create a `.env` file in the root directory by running ```cd LLM-Annotator```, ```touch .env```, and ```open .env``` with the following format (you only need the keys for the providers you use):
```ini
OPENAI_API_KEY=your-openai-key
ANTHROPIC_API_KEY=your-anthropic-key
GOOGLE_API_KEY=your-gemini-key
```
Replace `your-openai-key`, `your-anthropic-key` and `your-gemini-key` with the respective API keys. `OPENAI_API_KEY` is used by the GPT models, `ANTHROPIC_API_KEY` by `claude-3-7`, and `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) by the Gemini models.

### 4. Handling Data Sources
- **Google Colab**: Provide the **Google Sheet ID** for data loading.
- **Local Execution**: Place the required files inside the `data` folder.

## Usage
### 1. Running the Annotation Pipeline
Once set up, you can use the annotator in Python:
```python
from llm_annotator.main import annotate

annotate(
    model_list=["gpt-5.2", "gemini-2.5-flash"], # Any names from the Features list
    obs_list=["146", "170"], # Use "all" to annotate all utterances
    feature="Mathcompetent",
    transcript_source="xxxxx", # Can be either path or Google ID
    sheet_source="xxxxx", # Can be either path or Google ID
    prompt_path="data/prompts/prompt.txt", # Path to the user prompt
    system_prompt_path="data/prompts/system_prompt.txt",
    n_uttr=30, # No. of utterances to include in one LLM request
    if_wait=True, # This keeps the program running until the annotations are generated.
    mode="CoT", # This sets the annotations with advanced reasoning techniques
    save_dir="/content/Drive/result", # Directory to save the results into
)
```
We provided a tutorial python notebook. To access, use [this link](https://colab.research.google.com/github/EduNLP/LLM-Annotator/blob/main/Annotator_Tutorial.ipynb).

#### Video input (Gemini only)
For Gemini models, `annotate()` can attach a video clip of each utterance to the request. Set `use_video=True` and point `clip_base_dir` at a folder of pre-cut clips named `{clip_base_dir}/{obsid}/{obsid}_{segment}_{line}.mp4`:
```python
annotate(
    model_list=["gemini-2.5-flash"],
    ...,
    use_video=True,
    clip_base_dir="/content/drive/MyDrive/clips",
)
```
Clips that are missing are skipped, and other models ignore these two arguments. When `n_uttr=1`, clips for the `bwd_context_count` / `fwd_context_count` context utterances are attached as well.

### 2. Fetch
To fetch the result and generate annotations, we can use the ```fetch()``` function:
```python
from llm_annotator.main import fetch

feature = "Mathcompetent"
save_dir = "/content/Drive/result"
time_stamp="2025-05-06_13:38:36"

fetch(feature=feature, timestamp=time_stamp, save_dir=save_dir)
```
Note: The ```batch_dir``` parameter can be ignored. In this case, the results of the last batch request will be fetched.

### 3. Structure
The structure of the setup is presented below.
```
llm_annotator
|--data
|   |--prompts
|   |   |--prompt1.txt, prompt2.txt, ...
|   |--Role Features.xlsx
|   |--transcript_data.csv
|--result
|   |--feature1
|   |   |--date_time1
|   |   |   |--claude-3-7.json # Meta-data of claude batch request
|   |   |   |--gpt-4o.json # Meta-data of GPT-4o batch request
|   |   |   |--metadata.json # Meta-data of runtime
|   |   |   |--atn_df.csv # Annotated Result
|   |--feature2
...
```
