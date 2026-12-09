from .circuit import QCircuit
from .noise import NoiseModel
from .qpic import export_to
from .compiler import CircuitCompiler as CircuitCompiler


def compile_circuit(U, *args, **kwargs):
    # see CircuitCompiler documentation
    c = CircuitCompiler.standard_gate_set(*args, **kwargs)
    return c(U)


def load_circuit(filename: str) -> QCircuit:
    """
    Load a circuit saved with QCircuit.save

    Parameters
    ----------
    filename:
        the binary file

    Returns
    -------
    QCircuit
    """
    return QCircuit.load(filename=filename)
