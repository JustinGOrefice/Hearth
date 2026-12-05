from unittest.mock import Mock, patch

from mnist_classifier.cli import main


@patch("mnist_classifier.cli.create_model")
@patch("mnist_classifier.cli.load_data")
def test_main_trains_and_reports_metrics(
    mock_load_data: Mock,
    mock_create_model: Mock,
    monkeypatch,
    capsys,
) -> None:
    x_train, y_train, x_test, y_test = object(), object(), object(), object()
    mock_load_data.return_value = ((x_train, y_train), (x_test, y_test))
    model = Mock()
    model.evaluate.return_value = (0.25, 0.9)
    mock_create_model.return_value = model
    monkeypatch.setattr(
        "sys.argv", ["mnist-train", "--epochs", "2", "--batch-size", "64"]
    )

    main()

    model.fit.assert_called_once_with(x_train, y_train, epochs=2, batch_size=64)
    model.evaluate.assert_called_once_with(x_test, y_test, verbose=2)
    assert "Test accuracy: 0.9000" in capsys.readouterr().out
