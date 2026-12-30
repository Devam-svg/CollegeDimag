"""Optional password gate for a privately hosted shared workspace."""
from hashlib import sha256
import hmac
import os

import streamlit as st


def require_password():
    password = os.environ.get('COLLEGEDIMAG_PASSWORD')
    if not password:
        return
    expected = sha256(password.encode()).hexdigest()
    if hmac.compare_digest(st.session_state.get('_access_fingerprint', ''), expected):
        return
    st.title('CollegeDimag')
    st.caption('Sign in to this shared study workspace.')
    with st.form('workspace_sign_in'):
        entered = st.text_input('Workspace password', type='password')
        if st.form_submit_button('Sign in'):
            if hmac.compare_digest(sha256(entered.encode()).hexdigest(), expected):
                st.session_state['_access_fingerprint'] = expected
                st.rerun()
            st.error('Incorrect workspace password.')
    st.stop()
