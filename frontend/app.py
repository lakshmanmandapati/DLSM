"""Authenticated Streamlit client for the document API."""

import streamlit as st

from document_agent.api_client import (
    APIAuthenticationError,
    APIClientError,
    DocumentAPIClient,
)


st.set_page_config(
    page_title="Personal Document Assistant",
    page_icon="📚",
    layout="wide",
)


def _clear_authentication() -> None:
    st.session_state.pop("access_token", None)
    st.session_state.pop("username", None)


def _authenticated_client() -> DocumentAPIClient:
    return DocumentAPIClient(st.session_state.access_token)


def _submit_authentication(action: str) -> None:
    username_key = f"{action}_username"
    password_key = f"{action}_password"
    username = st.session_state.get(username_key, "")
    password = st.session_state.get(password_key, "")
    try:
        client = DocumentAPIClient()
        if action == "register":
            client.register(username, password)
        login = client.login(username, password)
    except APIClientError as error:
        st.session_state["auth_message"] = str(error)
        st.session_state["auth_message_type"] = "error"
    else:
        st.session_state["access_token"] = login["access_token"]
        st.session_state["username"] = username.strip().lower()
        st.session_state["auth_message"] = (
            "Account created and signed in."
            if action == "register"
            else "Signed in successfully."
        )
        st.session_state["auth_message_type"] = "success"
    finally:
        st.session_state[password_key] = ""


def _logout() -> None:
    try:
        _authenticated_client().logout()
    except APIClientError:
        st.session_state["auth_message"] = (
            "Signed out locally; the API session may already have expired."
        )
        st.session_state["auth_message_type"] = "info"
    else:
        st.session_state["auth_message"] = "Signed out."
        st.session_state["auth_message_type"] = "success"
    finally:
        _clear_authentication()


def _show_api_error(error: APIClientError) -> None:
    if isinstance(error, APIAuthenticationError):
        _clear_authentication()
        st.error("Your session expired or was revoked. Please log in again.")
    else:
        st.error(str(error))


if "auth_message" in st.session_state:
    message = st.session_state.pop("auth_message")
    message_type = st.session_state.pop("auth_message_type", "info")
    if message_type == "success":
        st.success(message)
    elif message_type == "error":
        st.error(message)
    else:
        st.info(message)

if not st.session_state.get("access_token"):
    st.title("Personal Document Assistant")
    st.write("Log in or create an account to access your private documents.")

    login_column, register_column = st.columns(2)
    with login_column:
        st.subheader("Log in")
        with st.form("login_form"):
            st.text_input("Username", key="login_username")
            st.text_input(
                "Password",
                type="password",
                key="login_password",
            )
            st.form_submit_button(
                "Log in",
                type="primary",
                on_click=_submit_authentication,
                args=("login",),
            )

    with register_column:
        st.subheader("Create an account")
        with st.form("register_form"):
            st.text_input("New username", key="register_username")
            st.text_input(
                "New password (at least 12 characters)",
                type="password",
                key="register_password",
            )
            st.form_submit_button(
                "Create account",
                on_click=_submit_authentication,
                args=("register",),
            )
    st.stop()

try:
    current_account = _authenticated_client().current_account()
except APIAuthenticationError:
    _clear_authentication()
    st.session_state["auth_message"] = (
        "Your session expired. Please log in again."
    )
    st.session_state["auth_message_type"] = "info"
    st.rerun()
except APIClientError as error:
    st.error(str(error))
    st.stop()

st.sidebar.title("📚 Personal Document Assistant")
st.sidebar.caption(f"Signed in as {current_account['username']}")
st.sidebar.button("Log out", on_click=_logout)
page = st.sidebar.radio(
    "Navigation",
    ("Dashboard", "Add Document", "Document Library", "Inspect Document"),
)

if page == "Dashboard":
    st.title("Your Document Library")
    st.write("Manage and inspect your private documents.")
    try:
        documents = _authenticated_client().list_documents()
    except APIClientError as error:
        _show_api_error(error)
        documents = []

    metric_column, types_column = st.columns(2)
    metric_column.metric("Your documents", len(documents))
    types_column.metric("Supported file types", 4)
    st.subheader("Recently added")
    recent_documents = documents[-5:][::-1]
    if recent_documents:
        st.dataframe(recent_documents, hide_index=True, width="stretch")
    else:
        st.info("No documents yet. Add a document to get started.")

elif page == "Add Document":
    st.title("Add a document")
    with st.form("add_document_form"):
        uploaded_file = st.file_uploader(
            "Choose a document",
            type=["txt", "pdf", "csv", "md"],
        )
        submitted = st.form_submit_button("Add document", type="primary")

    if submitted:
        if uploaded_file is None:
            st.error("Choose a supported file before importing.")
        else:
            try:
                result = _authenticated_client().upload(
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                )
            except APIClientError as error:
                _show_api_error(error)
            else:
                st.success(result["message"])

elif page == "Document Library":
    st.title("Your Document Library")
    try:
        documents = _authenticated_client().list_documents()
    except APIClientError as error:
        _show_api_error(error)
    else:
        if documents:
            st.dataframe(documents, hide_index=True, width="stretch")
        else:
            st.info("Your document library is empty.")

else:
    st.title("Inspect a document")
    with st.form("inspect_document_form"):
        document_id = st.number_input(
            "Document ID",
            min_value=1,
            step=1,
            value=1,
        )
        submitted = st.form_submit_button("Inspect document", type="primary")

    if submitted:
        try:
            document = _authenticated_client().inspect_document(int(document_id))
        except APIClientError as error:
            _show_api_error(error)
        else:
            st.subheader(document["name"])
            st.write(f"**ID:** {document['id']}")
            st.write(f"**File type:** {document['file_type']}")
            st.write(f"**Status:** {document['status']}")
            st.write(f"**File size:** {document['file_size']} bytes")
            st.write(f"**Imported at:** {document['imported_at']}")
            st.write(f"**SHA-256:** {document['sha256']}")
            if document["preview"] is not None:
                st.subheader("Content preview")
                st.text(document["preview"])
                if document["preview_truncated"]:
                    st.caption("Preview truncated.")
            else:
                st.info(document["preview_message"])
