# Backend test harness

Run commands from the backend directory with the backend development environment activated.

## Ordinary tests

Run `python -m pytest`. Scenario and turn tests explicitly select the local narrator identity and supply scripted generators for model outputs. The identity is a routing value in these tests. No real model generation is needed.

Database integration tests require a disposable, migrated PostgreSQL instance and `DDU_TEST_DB=1`. Without it, those tests are skipped. Use the stage-zero isolated backend check script for a complete database-enabled run. Never point the test database at a production instance.

## Provider readiness

`tests/test_ai_providers.py` uses an in-memory HTTP transport to exercise both narrator routes. It covers connected, unavailable, unauthorized, missing-model and connection-error responses. Session tests cover a ready Luna selection and an unavailable selection. These tests do not contact a live gateway.

## Live Luna smoke check

Run `python -m scripts.smoke_luna --live` in an environment configured with `INFERENCE_GATEWAY_BASE_URL` and `INFERENCE_GATEWAY_TOKEN`. Set `LUNA_MODEL_ID` if the gateway uses a different alias. Use the application's existing secret configuration and keep tokens out of source control and logs.

The command checks gateway readiness and the model list, then makes one structured Danish generation request. The client validates the response and provider metadata. It prints a small JSON result and exits nonzero on failure. The check requires the explicit `--live` flag and may consume provider quota. It does not create a game session or write to the database.
