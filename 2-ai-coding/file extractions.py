import streamlit as st, json
from groq import Groq
c = Groq(api_key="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")
t = st.text_area("Paste a messy invoice/email")
p = "Return ONLY valid JSON, no markdown, no code fences, no explanation , if the filled is not null return Keys: name(person being billed),date (invoice date),amount "
if st.button("Extract") and t:
    for n in range(1, 4):
        r = c.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role":"user","content":"Return ONLY JSON with name,date,amount,category from:\n"+t}]).choices[0].message.content
        try: 
            j = json.loads(r);
            break
        except ValueError:
            j = None
    if j:
        st.json(j)
    else:
        st.error(f"Failed after {n} tries: {r}")
    open("day3.md","a").write(f"| {t[:40]!r} | valid={bool(j)} | tries={n} | FIELDS CORRECT: ?/4 |\n")