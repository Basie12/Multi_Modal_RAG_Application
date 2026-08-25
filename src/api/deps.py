"""Request dependencies. Verifies the JWT and builds UserContext.

tenant_id is derived HERE from the verified token, never from the
request body or a client-settable header."""
