import streamlit as st
import pandas as pd
from pathlib import Path
from groq import Groq

# ---------------- Page setup ----------------
st.set_page_config(page_title="BankBo", page_icon="🏦")
st.title("🏦 BankBo - Banking Assistant")

# ---------------- Load CSV files ----------------
BASE_DIR = Path(__file__).resolve().parent
CUSTOMER_FILE = BASE_DIR / "customer.csv"   # Your uploaded file is singular: customer.csv
EMPLOYEE_FILE = BASE_DIR / "employees.csv"

def load_csv(path, label):
    if not path.exists():
        st.error(f"Missing {label} file: {path.name}. Put it in the same folder as this Python file.")
        st.stop()
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.error(f"Could not read {path.name}: {exc}")
        st.stop()

customers = load_csv(CUSTOMER_FILE, "customer")
employees = load_csv(EMPLOYEE_FILE, "employee")

# Normalize headers: remove spaces, make lowercase, and replace internal spaces with underscores.
customers.columns = (
    customers.columns.astype(str).str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
)
employees.columns = (
    employees.columns.astype(str).str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
)

required_customer_columns = {"customerid", "name", "phone", "account_type", "city"}
required_employee_columns = {"officer", "department", "day", "time", "available"}

missing_customer = required_customer_columns - set(customers.columns)
missing_employee = required_employee_columns - set(employees.columns)

if missing_customer:
    st.error("customer.csv is missing required columns: " + ", ".join(sorted(missing_customer)))
    st.stop()
if missing_employee:
    st.error("employees.csv is missing required columns: " + ", ".join(sorted(missing_employee)))
    st.stop()

# ---------------- Session state ----------------
if "bookings" not in st.session_state:
    st.session_state.bookings = []

# ---------------- API key ----------------
key = st.sidebar.text_input("Enter your Groq API Key", type="password")

# ---------------- Customer login ----------------
st.sidebar.subheader("Customer Login")
customer_names = customers["name"].dropna().astype(str).unique().tolist()
if not customer_names:
    st.error("No customer names found in customer.csv.")
    st.stop()

name = st.sidebar.selectbox("Select your name", customer_names)
customer = customers[customers["name"].astype(str) == name].iloc[0]
customer_id = str(customer["customerid"])

st.sidebar.success(f"Welcome {name}")

# Keep chat history separate for each selected customer.
chat_key = f"messages_{customer_id}"
if chat_key not in st.session_state:
    st.session_state[chat_key] = []

# ---------------- Chatbot rules ----------------
rule = """
You are BankBo, a professional banking customer-support assistant.

Rules:
1. Answer only banking-related questions and callback-booking questions.
2. Use only the information supplied in the authenticated customer's record.
3. Never invent balances, transactions, card details, loan details, or other missing information.
4. If a requested detail is not present in the customer's record, say it is not available in this demo record and offer a callback.
5. Never reveal full account numbers, passwords, PINs, or OTPs.
6. Do not reveal another customer's information.
7. For personal assistance, complaints, or additional support, suggest booking a callback.
8. For unrelated questions, say: "I can only help with banking questions and callback bookings."
9. Be clear and professional.
"""

st.divider()
st.subheader("💬 Chat with BankBo")

for message in st.session_state[chat_key]:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input("Ask your banking question...")

if question:
    st.session_state[chat_key].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    if not key:
        st.warning("Please enter your Groq API key in the sidebar.")
    else:
        # Only include columns that actually exist in your customer CSV.
        customer_info = f"""
Customer name: {customer['name']}
Customer ID: {customer['customerid']}
Phone: {customer['phone']}
Account type: {customer['account_type']}
City: {customer['city']}

This demo CSV does not contain account balance, card details, transaction history, or loan amount.
Do not claim to know those values.
"""

        try:
            client = Groq(api_key=key)
            messages = [{"role": "system", "content": rule + "\n\n" + customer_info}]
            messages.extend(st.session_state[chat_key])

            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=messages,
                temperature=0.2
            )
            answer = response.choices[0].message.content or "Sorry, I could not generate a response."
        except Exception as exc:
            answer = f"Could not contact the chatbot service. Check your API key and internet connection. Details: {exc}"

        st.session_state[chat_key].append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.write(answer)

# ---------------- Callback booking ----------------
st.divider()
st.subheader("📞 Book a Callback with a Bank Officer")

reasons = [
    "Loan enquiry",
    "Card blocked / lost",
    "Account opening",
    "Failed transactions",
    "Fixed deposit",
    "Net banking help",
    "Complaint",
    "Other"
]

# Clean available values and keep only employees marked yes.
employees["available"] = employees["available"].astype(str).str.strip().str.lower()
free = employees[employees["available"] == "yes"].copy()

if not free.empty:
    free["slot"] = (
        free["officer"].astype(str).str.strip()
        + " (" + free["department"].astype(str).str.strip() + ") - "
        + free["day"].astype(str).str.strip() + " "
        + free["time"].astype(str).str.strip()
    )

with st.form("booking_form"):
    booking_name = st.selectbox("Your name", customer_names)
    reason = st.selectbox("Reason for callback", reasons)

    if not free.empty:
        slot = st.selectbox("Choose an available officer slot", free["slot"].tolist())
    else:
        slot = None
        st.warning("No available officer slots currently.")

    submit = st.form_submit_button("Book Callback", disabled=free.empty)

    if submit and slot:
        selected_customer = customers[customers["name"].astype(str) == booking_name].iloc[0]

        already_booked = any(
            str(b.get("slot", "")).strip() == str(slot).strip()
            for b in st.session_state.bookings
        )

        if already_booked:
            st.error("This slot already has a callback request. Please choose another slot.")
        else:
            booking = {
                "customer_id": str(selected_customer["customerid"]),
                "name": str(selected_customer["name"]),
                "phone": str(selected_customer["phone"]),
                "reason": reason,
                "slot": slot,
                "status": "Requested"
            }
            st.session_state.bookings.append(booking)
            st.success(f"Callback requested for {booking_name}!")
            st.write("Reason:", reason)
            st.write("Officer slot:", slot)

# ---------------- Availability and requests ----------------
with st.expander("View Bank Officer Availability"):
    st.dataframe(employees, hide_index=True, use_container_width=True)

with st.expander("View Callback Requests"):
    if st.session_state.bookings:
        st.dataframe(pd.DataFrame(st.session_state.bookings), hide_index=True, use_container_width=True)
    else:
        st.info("No callback requests yet.")
