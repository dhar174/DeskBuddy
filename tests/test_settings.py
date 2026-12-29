from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

import deskbuddy.settings as settings_module
from deskbuddy.settings import Settings, SettingsError, load_settings


@pytest.fixture
def app_roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path, Path]:
    data_root = tmp_path / "user-data"
    cache_root = tmp_path / "user-cache"
    config_root = tmp_path / "user-config"
    monkeypatch.setattr(settings_module, "user_data_path", lambda *args, **kwargs: data_root)
    monkeypatch.setattr(settings_module, "user_cache_path", lambda *args, **kwargs: cache_root)
    monkeypatch.setattr(settings_module, "user_config_path", lambda *args, **kwargs: config_root)
    return data_root, cache_root, config_root


def test_defaults_are_safe_immutable_and_do_not_create_directories(
    app_roots: tuple[Path, Path, Path],
) -> None:
    data_root, cache_root, _ = app_roots

    settings = Settings()

    assert settings.model_provider == "disabled"
    assert settings.device == "auto"
    assert settings.robot_host == "127.0.0.1"
    assert settings.robot_bind_address == "127.0.0.1"
    assert settings.robot_port == 8888
    assert settings.openai_api_key is None
    assert settings.checkpoint_dir is None
    assert settings.tokenizer_dir is None
    assert settings.data_dir == data_root.resolve()
    assert settings.cache_dir == cache_root.resolve()
    assert settings.offload_dir == (cache_root / "offload").resolve()
    assert not data_root.exists()
    assert not cache_root.exists()
    with pytest.raises((ValidationError, TypeError)):
        settings.robot_port = 9000  # type: ignore[misc]


def test_relative_paths_resolve_from_user_data_not_current_working_directory(
    app_roots: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_root, _, _ = app_roots
    checkout_cwd = tmp_path / "checkout"
    checkout_cwd.mkdir()
    monkeypatch.chdir(checkout_cwd)

    settings = Settings(
        data_dir=Path("deskbuddy"), cache_dir=Path("cache"), offload_dir=Path("offload")
    )

    assert settings.data_dir == (data_root / "deskbuddy").resolve()
    assert settings.cache_dir == (settings.data_dir / "cache").resolve()
    assert settings.offload_dir == (settings.data_dir / "offload").resolve()
    assert not (checkout_cwd / "deskbuddy").exists()


def test_data_path_stays_inside_application_data_directory(
    app_roots: tuple[Path, Path, Path],
) -> None:
    settings = Settings()

    assert settings.data_path("history.json") == settings.data_dir / "history.json"
    with pytest.raises(SettingsError, match="inside data_dir"):
        settings.data_path("../outside.json")


def test_directories_are_created_only_after_explicit_prepare(
    app_roots: tuple[Path, Path, Path],
) -> None:
    data_root, cache_root, _ = app_roots
    settings = Settings()

    assert not data_root.exists()
    assert not cache_root.exists()
    settings.prepare_directories()
    assert data_root.is_dir()
    assert cache_root.is_dir()
    assert (cache_root / "offload").is_dir()


def test_source_precedence_is_overrides_then_environment_then_dotenv_then_toml(
    tmp_path: Path, app_roots: tuple[Path, Path, Path]
) -> None:
    config_file = tmp_path / "deskbuddy.toml"
    config_file.write_text("[deskbuddy]\nrobot_port = 6100\n", encoding="utf-8")
    env_file = tmp_path / ".env"
    env_file.write_text("DESKBUDDY_ROBOT_PORT=6200\n", encoding="utf-8")

    from_toml = load_settings(config_file=config_file, environ={})
    from_dotenv = load_settings(config_file=config_file, env_file=env_file, environ={})
    from_environment = load_settings(
        config_file=config_file,
        env_file=env_file,
        environ={"DESKBUDDY_ROBOT_PORT": "6300"},
    )
    from_override = load_settings(
        config_file=config_file,
        env_file=env_file,
        environ={"DESKBUDDY_ROBOT_PORT": "6300"},
        overrides={"robot_port": 6400},
    )

    assert from_toml.robot_port == 6100
    assert from_dotenv.robot_port == 6200
    assert from_environment.robot_port == 6300
    assert from_override.robot_port == 6400


def test_environment_variable_names_are_provider_specific_and_secrets_are_redacted(
    app_roots: tuple[Path, Path, Path],
) -> None:
    settings = load_settings(environ={"OPENAI_API_KEY": "super-secret"})

    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "super-secret"
    assert "super-secret" not in repr(settings)
    assert "super-secret" not in settings.model_dump_json()
    assert "**********" in settings.model_dump_json()
    with pytest.raises(SettingsError, match="OPENAI_API_KEY") as error:
        load_settings(environ={"DESKBUDDY_MODEL_PROVIDER": "openai"})
    assert "super-secret" not in str(error.value)


def test_canonical_robot_settings_keep_client_bind_secret_and_deadlines_distinct(
    app_roots: tuple[Path, Path, Path],
) -> None:
    settings = load_settings(
        environ={
            "DESKBUDDY_ROBOT_HOST": "robot.example",
            "DESKBUDDY_ROBOT_BIND_ADDRESS": "127.0.0.2",
            "DESKBUDDY_ROBOT_PORT": "9000",
            "DESKBUDDY_ROBOT_AUTH_SECRET": "canonical-test-secret",
            "DESKBUDDY_ROBOT_CONNECT_TIMEOUT_SECONDS": "2.5",
            "DESKBUDDY_ROBOT_TIMEOUT_SECONDS": "75",
            # PR #28 must adapt to Settings rather than maintaining these aliases.
            "DESKBUDDY_ROBOT_SECRET": "unused-alias-secret",
            "DESKBUDDY_ROBOT_CONNECT_TIMEOUT": "invalid-alias",
            "DESKBUDDY_ROBOT_READ_TIMEOUT": "invalid-alias",
            "DESKBUDDY_ROBOT_WRITE_TIMEOUT": "invalid-alias",
            "DESKBUDDY_ROBOT_REQUEST_TIMEOUT": "invalid-alias",
        }
    )

    assert settings.robot_host == "robot.example"
    assert settings.robot_bind_address == "127.0.0.2"
    assert settings.robot_port == 9000
    assert settings.robot_auth_secret is not None
    assert settings.robot_auth_secret.get_secret_value() == "canonical-test-secret"
    assert settings.robot_connect_timeout_seconds == 2.5
    assert settings.robot_timeout_seconds == 75
    assert "canonical-test-secret" not in repr(settings)
    assert "unused-alias-secret" not in repr(settings)


@pytest.mark.parametrize("contents", ["", "robot_port=3000\n", "[deskbuddy]\nport = 3000\n"])
def test_explicit_config_requires_a_valid_deskbuddy_table(
    tmp_path: Path, contents: str, app_roots: tuple[Path, Path, Path]
) -> None:
    config_file = tmp_path / "bad.toml"
    config_file.write_text(contents, encoding="utf-8")

    with pytest.raises(SettingsError):
        load_settings(config_file=config_file, environ={})


def test_missing_or_malformed_explicit_config_fails_with_actionable_error(
    tmp_path: Path, app_roots: tuple[Path, Path, Path]
) -> None:
    missing = tmp_path / "missing.toml"
    malformed = tmp_path / "malformed.toml"
    malformed.write_text("[deskbuddy\nrobot_port = 42", encoding="utf-8")

    with pytest.raises(SettingsError, match="Cannot read configuration"):
        load_settings(config_file=missing, environ={})
    with pytest.raises(SettingsError, match="Cannot read configuration"):
        load_settings(config_file=malformed, environ={})


def test_missing_explicit_dotenv_file_fails(
    tmp_path: Path, app_roots: tuple[Path, Path, Path]
) -> None:
    with pytest.raises(SettingsError, match="Environment file does not exist"):
        load_settings(env_file=tmp_path / "missing.env", environ={})


def test_unknown_config_fields_fail_closed(
    tmp_path: Path, app_roots: tuple[Path, Path, Path]
) -> None:
    config_file = tmp_path / "unknown.toml"
    config_file.write_text("[deskbuddy]\nfuture_typo = true\n", encoding="utf-8")

    with pytest.raises(SettingsError, match="Extra inputs are not permitted"):
        load_settings(config_file=config_file, environ={})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("robot_port", "not-a-port", "robot_port"),
        ("robot_port", 0, "robot_port"),
        ("robot_port", 65536, "robot_port"),
        ("robot_timeout_seconds", 0, "robot_timeout_seconds"),
        ("robot_connect_timeout_seconds", -1, "robot_connect_timeout_seconds"),
        ("model_provider", "other", "model_provider"),
        ("model_provider", "openai", "OPENAI_API_KEY"),
        ("device", "tpu", "device"),
        ("gpu_memory_limit", "a lot", "gpu_memory_limit"),
        ("cpu_memory_limit", "0GiB", "cpu_memory_limit"),
        ("local_model_endpoint", "file:///tmp/model", "local_model_endpoint"),
        ("robot_host", " ", "robot_host"),
    ],
)
def test_invalid_values_fail_with_the_field_or_requirement_named(
    field: str, value: object, message: str, app_roots: tuple[Path, Path, Path]
) -> None:
    with pytest.raises(SettingsError, match=message):
        load_settings(overrides={field: value}, environ={})


@pytest.mark.parametrize("endpoint", ["http://localhost:65536", "http://localhost:not-a-port"])
def test_invalid_local_endpoint_ports_fail_early(
    endpoint: str, app_roots: tuple[Path, Path, Path]
) -> None:
    with pytest.raises(SettingsError, match="URL port"):
        load_settings(overrides={"local_model_endpoint": endpoint}, environ={})


def test_resource_limit_mapping_is_rejected_as_invalid_configuration(
    app_roots: tuple[Path, Path, Path],
) -> None:
    with pytest.raises(SettingsError, match="gpu_memory_limit"):
        load_settings(overrides={"gpu_memory_limit": {0: "4096MiB"}}, environ={})


@pytest.mark.parametrize("camera_source", ["0", 0, "http://127.0.0.1:8080/stream"])
def test_camera_indices_and_stream_urls_are_valid_optional_sources(
    camera_source: str | int, app_roots: tuple[Path, Path, Path]
) -> None:
    settings = load_settings(overrides={"camera_source": camera_source}, environ={})

    if camera_source == "0":
        assert settings.camera_source == 0
    else:
        assert settings.camera_source == camera_source


def test_camera_image_path_resolves_from_data_dir_and_must_exist(
    tmp_path: Path, app_roots: tuple[Path, Path, Path]
) -> None:
    data_dir = tmp_path / "app-data"
    data_dir.mkdir()
    image = data_dir / "frame.png"
    image.write_bytes(b"image fixture; no decoder is invoked")

    settings = load_settings(
        overrides={"data_dir": data_dir, "camera_source": "frame.png"}, environ={}
    )

    assert settings.camera_source == str(image.resolve())
    with pytest.raises(SettingsError, match="camera_source"):
        load_settings(overrides={"data_dir": data_dir, "camera_source": "missing.png"}, environ={})


@pytest.mark.parametrize("field", ["openai_api_key", "robot_auth_secret"])
@pytest.mark.parametrize("empty_value", ["", "   ", SecretStr(" ")])
def test_empty_optional_credentials_are_normalized_to_unconfigured(
    field: str,
    empty_value: str | SecretStr,
    app_roots: tuple[Path, Path, Path],
) -> None:
    settings = load_settings(overrides={field: empty_value}, environ={})

    assert getattr(settings, field) is None


def test_blank_secret_cannot_satisfy_selected_cloud_provider(
    app_roots: tuple[Path, Path, Path],
) -> None:
    with pytest.raises(SettingsError, match="requires OPENAI_API_KEY"):
        load_settings(
            overrides={
                "model_provider": "openai",
                "openai_api_key": SecretStr("   "),
            },
            environ={},
        )


@pytest.mark.parametrize("field", ["checkpoint_dir", "tokenizer_dir"])
def test_explicit_model_directories_must_exist(
    field: str, tmp_path: Path, app_roots: tuple[Path, Path, Path]
) -> None:
    absent = tmp_path / "not-installed"

    with pytest.raises(SettingsError, match=field):
        load_settings(overrides={field: absent}, environ={})
    with pytest.raises(SettingsError, match=f"DESKBUDDY_{field.upper()}"):
        Settings().require_path(field)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["checkpoint_dir", "tokenizer_dir"])
def test_empty_optional_model_paths_stay_unconfigured_until_required(
    field: str, app_roots: tuple[Path, Path, Path]
) -> None:
    settings = load_settings(overrides={field: ""}, environ={})

    assert getattr(settings, field) is None
    with pytest.raises(SettingsError, match=f"DESKBUDDY_{field.upper()}"):
        settings.require_path(field)  # type: ignore[arg-type]


def test_checkpoint_and_tokenizer_paths_accept_existing_directories(
    tmp_path: Path, app_roots: tuple[Path, Path, Path]
) -> None:
    checkpoint = tmp_path / "checkpoint"
    tokenizer = tmp_path / "tokenizer"
    checkpoint.mkdir()
    tokenizer.mkdir()

    settings = Settings(checkpoint_dir=checkpoint, tokenizer_dir=tokenizer)

    assert settings.require_path("checkpoint_dir") == checkpoint.resolve()
    assert settings.require_path("tokenizer_dir") == tokenizer.resolve()


def test_non_directory_storage_path_fails(
    tmp_path: Path, app_roots: tuple[Path, Path, Path]
) -> None:
    file_path = tmp_path / "file"
    file_path.write_text("not a directory", encoding="utf-8")

    with pytest.raises(SettingsError, match="data_dir must be a directory"):
        load_settings(overrides={"data_dir": file_path}, environ={})


def test_optional_capabilities_remain_unconfigured_by_default(
    app_roots: tuple[Path, Path, Path],
) -> None:
    settings = Settings()

    assert settings.model_provider == "disabled"
    assert settings.openai_api_key is None
    assert settings.camera_source is None
    assert settings.checkpoint_dir is None
    assert settings.tokenizer_dir is None


def test_resource_limits_and_device_resolution_are_lazy() -> None:
    class FakeTorch:
        class cuda:
            @staticmethod
            def is_available() -> bool:
                return False

        class backends:
            class mps:
                @staticmethod
                def is_available() -> bool:
                    return False

    assert Settings().resource_limits() is None
    assert Settings(gpu_memory_limit="8GiB", cpu_memory_limit="4096MiB").resource_limits() == {
        0: "8GiB",
        "cpu": "4096MiB",
    }
    assert Settings().torch_device(FakeTorch) == "cpu"
    with pytest.raises(SettingsError, match="available CUDA device"):
        Settings(device="cuda").torch_device(FakeTorch)


@pytest.mark.parametrize(
    "source",
    [
        "http://",
        "rtsp:///stream",
        "://camera.example/live",
        "123://camera.example/live",
        "http://camera.example:not-a-port/live",
        "http://camera.example:65536/live",
        "http://camera.example:-1/live",
        "http://camera.example:0/live",
        "http://camera.example:/live",
        "http://[::1/live",
        "http://bad host/live",
        "http://cam\nera.example/live",
        "http://camera\\bad/live",
    ],
)
def test_malformed_camera_urls_fail_before_runtime(
    source: str, app_roots: tuple[Path, Path, Path]
) -> None:
    with pytest.raises(SettingsError, match="camera URL requires"):
        load_settings(overrides={"camera_source": source}, environ={})


@pytest.mark.parametrize(
    "source",
    [
        "http://camera.example/live",
        "https://camera.example:443/mjpeg",
        "rtsp://camera.example:554/live",
        "rtsps://camera.example:65535/live",
        "tcp://127.0.0.1:56000",
        "http://[::1]:8080/live",
        "rtsp://user:password@camera.example/live",
    ],
)
def test_valid_camera_urls_need_no_hardware_or_network(
    source: str, app_roots: tuple[Path, Path, Path]
) -> None:
    assert load_settings(overrides={"camera_source": source}, environ={}).camera_source == source


def test_camera_url_validation_does_not_echo_embedded_credentials(
    app_roots: tuple[Path, Path, Path],
) -> None:
    with pytest.raises(SettingsError) as raised:
        load_settings(
            environ={
                "DESKBUDDY_CAMERA_SOURCE": "rtsp://user:do-not-echo-me@camera.example:bad/live"
            }
        )
    assert "camera URL requires" in str(raised.value)
    assert "do-not-echo-me" not in str(raised.value)


def test_settings_to_client_and_server_transport_config_mapping(
    app_roots: tuple[Path, Path, Path],
) -> None:
    from transport.config import TransportConfig

    settings = load_settings(
        environ={
            "DESKBUDDY_ROBOT_HOST": "192.168.1.100",
            "DESKBUDDY_ROBOT_BIND_ADDRESS": "0.0.0.0",
            "DESKBUDDY_ROBOT_PORT": "9123",
            "DESKBUDDY_ROBOT_AUTH_SECRET": "canonical-auth-secret-12345",
            "DESKBUDDY_ROBOT_CONNECT_TIMEOUT_SECONDS": "3.5",
            "DESKBUDDY_ROBOT_TIMEOUT_SECONDS": "42.0",
        }
    )

    # 1. Client TransportConfig
    client_cfg = TransportConfig.from_settings(settings, role="client")
    assert client_cfg.host == "192.168.1.100"
    assert client_cfg.port == 9123
    assert client_cfg.secret == "canonical-auth-secret-12345"
    assert client_cfg.connect_timeout == 3.5
    assert client_cfg.read_timeout == 42.0
    assert client_cfg.write_timeout == 42.0
    assert client_cfg.request_timeout == 42.0

    # 2. Server TransportConfig
    server_cfg = TransportConfig.from_settings(settings, role="server")
    assert server_cfg.host == "0.0.0.0"
    assert server_cfg.port == 9123
    assert server_cfg.secret == "canonical-auth-secret-12345"
    assert server_cfg.connect_timeout == 3.5
    assert server_cfg.read_timeout == 42.0
    assert server_cfg.write_timeout == 42.0
    assert server_cfg.request_timeout == 42.0

    # 3. Client host and server bind address remain distinct
    assert client_cfg.host != server_cfg.host
    assert client_cfg.host == settings.robot_host
    assert server_cfg.host == settings.robot_bind_address

    # 4. Helper classmethods
    assert TransportConfig.for_client(settings).host == "192.168.1.100"
    assert TransportConfig.for_server(settings).host == "0.0.0.0"

    # 5. Invalid role fails explicitly
    with pytest.raises(ValueError, match="Invalid role"):
        TransportConfig.from_settings(settings, role="gateway")  # type: ignore[arg-type]


def test_settings_to_transport_config_missing_or_blank_secret_fails_closed(
    app_roots: tuple[Path, Path, Path],
) -> None:
    from transport.config import TransportConfig
    from transport.protocol import AuthenticationError

    # Missing secret (None)
    settings_none = load_settings(environ={})
    assert settings_none.robot_auth_secret is None
    with pytest.raises(AuthenticationError) as exc_none:
        TransportConfig.from_settings(settings_none, role="client")
    assert "Missing robot authentication secret" in str(exc_none.value)

    # Blank / whitespace secret
    settings_blank = load_settings(environ={"DESKBUDDY_ROBOT_AUTH_SECRET": "   "})
    assert settings_blank.robot_auth_secret is None
    with pytest.raises(AuthenticationError) as exc_blank:
        TransportConfig.from_settings(settings_blank, role="server")
    assert "Missing robot authentication secret" in str(exc_blank.value)


@pytest.mark.parametrize(
    ("env_var", "bad_value"),
    [
        ("DESKBUDDY_ROBOT_PORT", "0"),
        ("DESKBUDDY_ROBOT_PORT", "65536"),
        ("DESKBUDDY_ROBOT_PORT", "-1"),
        ("DESKBUDDY_ROBOT_PORT", "not-a-port"),
        ("DESKBUDDY_ROBOT_TIMEOUT_SECONDS", "0"),
        ("DESKBUDDY_ROBOT_TIMEOUT_SECONDS", "-5"),
        ("DESKBUDDY_ROBOT_TIMEOUT_SECONDS", "nan"),
        ("DESKBUDDY_ROBOT_TIMEOUT_SECONDS", "inf"),
        ("DESKBUDDY_ROBOT_TIMEOUT_SECONDS", "not-a-number"),
        ("DESKBUDDY_ROBOT_CONNECT_TIMEOUT_SECONDS", "0"),
        ("DESKBUDDY_ROBOT_CONNECT_TIMEOUT_SECONDS", "-1.5"),
        ("DESKBUDDY_ROBOT_CONNECT_TIMEOUT_SECONDS", "nan"),
        ("DESKBUDDY_ROBOT_CONNECT_TIMEOUT_SECONDS", "inf"),
        ("DESKBUDDY_ROBOT_CONNECT_TIMEOUT_SECONDS", "not-a-number"),
    ],
)
def test_malformed_robot_configuration_fails_closed_without_silent_defaults(
    env_var: str, bad_value: str, app_roots: tuple[Path, Path, Path]
) -> None:
    with pytest.raises(SettingsError):
        load_settings(environ={env_var: bad_value})


def test_history_policy_defaults_and_env_overrides(
    app_roots: tuple[Path, Path, Path],
) -> None:
    defaults = load_settings(environ={})
    assert defaults.max_history_messages == 20
    assert defaults.max_history_chars == 8000
    assert defaults.history_checkpoint_turns == 10

    configured = load_settings(
        environ={
            "DESKBUDDY_MAX_HISTORY_MESSAGES": "12",
            "DESKBUDDY_MAX_HISTORY_CHARS": "4096",
            "DESKBUDDY_HISTORY_CHECKPOINT_TURNS": "5",
        }
    )
    assert configured.max_history_messages == 12
    assert configured.max_history_chars == 4096
    assert configured.history_checkpoint_turns == 5


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("max_history_messages", 1),
        ("max_history_messages", 0),
        ("max_history_messages", -4),
        ("max_history_messages", True),
        ("max_history_messages", 4.5),
        ("max_history_chars", 99),
        ("max_history_chars", 0),
        ("max_history_chars", False),
        ("max_history_chars", 500.5),
        ("history_checkpoint_turns", 0),
        ("history_checkpoint_turns", -1),
        ("history_checkpoint_turns", True),
        ("history_checkpoint_turns", 2.5),
    ],
)
def test_invalid_history_policy_values_fail_closed(
    field: str, bad_value: object, app_roots: tuple[Path, Path, Path]
) -> None:
    with pytest.raises(SettingsError, match=field):
        load_settings(overrides={field: bad_value}, environ={})
