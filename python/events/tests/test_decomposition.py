import pytest
from hydrotools.events.event_detection import decomposition as ev

import pandas as pd
import numpy as np

def test_list_events():
    # Create trend
    t = np.linspace(1.0, 1001.0, 1000)
    trend = 100.0 * np.exp(-0.002 * t)

    # Create event
    zero_flows = np.zeros(500)
    event_flows = 1000.0 * np.exp(-0.004 * t[:500])
    event_flows = np.concatenate([zero_flows, event_flows])

    # Sum total flow
    flow = trend + event_flows

    # Create streamflow time series
    series = pd.Series(
        flow,
        index=pd.date_range(
            start=pd.to_datetime('2018-01-01'),
            periods=len(t),
            freq='h'),
        name='streamflow'
    )

    # Detect event
    events = ev.list_events(series, '6h', '7D')

    # Should detect a single event
    assert len(events.index) == 1

def test_list_events_noise():
    # Create trend
    t = np.linspace(1.0, 1001.0, 1000)
    trend = 100.0 * np.exp(-0.002 * t)

    # Create event
    zero_flows = np.zeros(500)
    event_flows = 1000.0 * np.exp(-0.004 * t[:500])
    event_flows = np.concatenate([zero_flows, event_flows])

    # Simulate noise
    x = np.linspace(0.0, 334*np.pi, 1000)
    noise = 5.0 * np.sin(x)

    # Sum total flow
    flow = trend + event_flows + noise

    # Create streamflow time series
    series = pd.Series(
        flow,
        index=pd.date_range(
            start=pd.to_datetime('2018-01-01'),
            periods=len(t),
            freq='h'),
        name='streamflow'
    )
    
    # Detect event
    events = ev.list_events(series, '6h', '7D', '6h', '7h')

    # Should detect a single event
    assert len(events.index) == 1

    # Start should have been shifted
    assert events['start'].iloc[0] == pd.Timestamp("2018-01-21 19:00:00")

def test_local_minimum_datetime_exception():
    # Build a series
    series = pd.Series(
        data=[i for i in range(10)],
        index=[i for i in range(10)]
    )

    # Test local minimum
    with pytest.raises(Exception):
        idx = ev.find_local_minimum(
            pd.Timestamp('2020-01-01 01:00'),
            '3h',
            series
        )

def test_origin_not_idx():
    # Build a series
    series = pd.Series(
        data=[i for i in range(10)],
        index=pd.date_range(
            start=pd.to_datetime('2018-01-01'),
            periods=10,
            freq='h'),
        name='streamflow'
    )

    # Test local minimum
    with pytest.raises(Exception):
        idx = ev.find_local_minimum(
            pd.Timestamp('2020-01-01 01:00'),
            '3h',
            series
        )

def test_bad_time_series_idx():
    # Not datetime
    series = pd.Series(
        data=[i for i in range(5)],
        index=[i for i in range(5)]
    )
    with pytest.raises(Exception):
        events = ev.list_events(series, '6h', '7D')

    # Not monotonic
    series = pd.Series(
        data=[i for i in range(5)],
        index=[
            pd.to_datetime('2018-01-01 04:00'),
            pd.to_datetime('2018-01-01 01:00'),
            pd.to_datetime('2018-01-01 02:00'),
            pd.to_datetime('2018-01-01 03:00'),
            pd.to_datetime('2018-01-01 05:00')
        ],
        name='streamflow'
    )
    with pytest.raises(Exception):
        events = ev.list_events(series, '6h', '7D')

    # Duplicated
    series = pd.Series(
        data=[i for i in range(5)],
        index=[
            pd.to_datetime('2018-01-01 00:00'),
            pd.to_datetime('2018-01-01 01:00'),
            pd.to_datetime('2018-01-01 02:00'),
            pd.to_datetime('2018-01-01 03:00'),
            pd.to_datetime('2018-01-01 03:00')
        ],
        name='streamflow'
    )
    with pytest.raises(Exception):
        events = ev.list_events(series, '6h', '7D')

def test_null_warning():
    series = pd.Series(
        data=[1.0, 1.0, np.nan, 1.0, 1.0],
        index=[
            pd.to_datetime('2018-01-01 01:00'),
            pd.to_datetime('2018-01-01 02:00'),
            pd.to_datetime('2018-01-01 03:00'),
            pd.to_datetime('2018-01-01 04:00'),
            pd.to_datetime('2018-01-01 05:00')
        ],
        name='streamflow'
    )
    with pytest.warns(UserWarning):
        events = ev.list_events(series, '6h', '7D')


@pytest.mark.parametrize("points, spans", [
    ([], []),
    ([False, False], []),
    ([True], [(0, 0)]),
    ([True, True, False], [(0, 1)]),
    ([False, True, True], [(1, 2)]),
    ([True, True, True], [(0, 2)]),
    ([True, False, True], [(0, 0), (2, 2)]),
    ([True, False, True, True, False, True], [(0, 0), (2, 3), (5, 5)]),
])
def test_event_boundaries_include_series_edges(points, spans):
    times = pd.date_range("2024-01-01", periods=len(points), freq="15min", tz="UTC")
    flags = pd.Series(points, index=times, dtype=bool)
    expected = pd.DataFrame({
        "start": times.take([start for start, _ in spans]),
        "end": times.take([end for _, end in spans]),
    })
    pd.testing.assert_frame_equal(ev.event_boundaries(flags), expected)


def test_list_events_with_start_adjusted_to_first_sample():
    times = pd.date_range("2024-01-01", periods=12, freq="15min", tz="UTC")
    flow = pd.Series([2, 4, 8, 6, 3, 2, 2, 2, 2, 2, 2, 2], index=times)
    events = ev.list_events(flow, "15min", "3h", "15min", "30min")
    expected = pd.DataFrame({"start": times[[0]], "end": times[[5]]})
    pd.testing.assert_frame_equal(events, expected)

def test_event_boundaries_treat_missing_points_as_outside_events():
    times = pd.date_range("2024-01-01", periods=3, freq="15min", tz="UTC")
    points = pd.Series([True, pd.NA, True], index=times, dtype="boolean")
    bounds = times[[0, 2]]
    expected = pd.DataFrame({"start": bounds, "end": bounds})
    pd.testing.assert_frame_equal(ev.event_boundaries(points), expected)
