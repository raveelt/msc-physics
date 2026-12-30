import h5py
import json


# ============================================================
# Reading measurement data
# ============================================================

def h5_to_array(filename, dataset_key):
    """
    Read a measurement dataset and its sweep axes.

    Returns
    -------
    data, x, y : numpy arrays
    """

    with h5py.File(filename, "r") as f:

        data = f[dataset_key][()]
        x = f["sweepgates_x"][()]
        y = f["sweepgates_y"][()]

    return data, x, y


# ============================================================
# Reading metadata
# ============================================================

def _decode_attribute(value):
    """
    Decode an HDF5 attribute into a Python object where possible.
    """

    # Convert byte strings into regular strings
    if isinstance(value, bytes):
        value = value.decode("utf-8")

    # Convert JSON strings into Python dictionaries or lists
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value

    return value


def get_metadata(filename):
    """
    Read all metadata attributes from an HDF5 file.

    Returns
    -------
    metadata : dict
        Dictionary containing decoded metadata.
    """

    with h5py.File(filename, "r") as f:

        attributes = f["metadata"].attrs

        metadata = {
            key: _decode_attribute(value)
            for key, value in attributes.items()
        }

    return metadata


# ============================================================
# Extracting instrument settings
# ============================================================

def get_dac_values(metadata):
    """
    Extract DAC settings indexed by channel name.

    Values are returned as recorded by the DAC, without
    correcting for external voltage dividers.
    """

    channels = metadata["instr_logs"]["getFDstatus()"]["DAC_channels"]

    gates = {}

    for channel in channels.values():

        name = channel["name"]
        value = float(channel["value"])

        gates[name] = value

    return gates
