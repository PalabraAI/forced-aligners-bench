Your task is to:
1. Find out number of supported languages by seamless aligner - and add this information into /mnt/diarnfs/code/aligners_bench/aligners/seamless/README.md
2. Add/embed following project here: /mnt/diarnfs/code/data_pipes/audio_data_pipeline/processors/llm_api_tn - we need it very due to the fact that fleurs transcripts are not normalized. Add .env here to specify any API keys if needed (speechmatics or gemini for text normalization). By default I want always to use text normalization in this benchmark from now on with ligthest text normalization mode - please add this information into README.md.
3. Run testing of seamless aligner only on following 20 languages from fleurs (with text normalization enabled, only test sets):  
pt	Portuguese
nl	Dutch
pl	Polish
hu	Hungarian
uk	Ukrainian
ro	Romanian
vi	Vietnamese
fi	Finnish
he	Hebrew
sv	Swedish
da	Danish
cs	Czech
sk	Slovak
tr	Turkish
id	Indonesian
kk	Kazakh