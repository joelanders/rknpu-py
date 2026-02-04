# SPDX-License-Identifier: GPL-3.0-or-later
"""Tiling strategies and PC chaining for NPU operations.

This module centralizes the logic for:
1. Computing tile sizes based on hardware constraints
2. Applying PC chaining to chained tile execution

Designed for backward compatibility - existing code continues to work,
new code can use the strategy classes directly.

Example:
    >>> # Old way (still works):
    >>> M_tile = _compute_m_tile(K_aligned)
    >>> n_tiles = (M + M_tile - 1) // M_tile
    >>> for i in range(n_tiles - 1):
    ...     patch_pc_chain(regcmds[i], next_addr)
    >>>
    >>> # New way (encapsulated):
    >>> strategy = MTilingStrategy(M, K_aligned, Mp)
    >>> n_tiles = strategy.n_tiles
    >>> M_tile = strategy.tile_size
    >>> strategy.apply_chaining(regcmd_buf, all_regcmds)
"""

from .regcmd import (
    REGCMD_COUNT, patch_pc_chain,
    NPU_CBUF_BANK_SIZE, NPU_CBUF_BANKS, NPU_MAX_N_PER_SUBMIT,
    pad_m,
)


# ---------------------------------------------------------------------------
# Backward-compatible: Keep existing function working
# ---------------------------------------------------------------------------

def _compute_m_tile(K_aligned):
    """Maximum M_tile that fits in CBUF for given K_aligned (FP16).

    This function is kept for backward compatibility. New code should use
    MTilingStrategy which encapsulates both tile computation and chaining.

    Parameters
    ----------
    K_aligned : int
        K dimension aligned to 32.

    Returns
    -------
    int
        Maximum tile size for M dimension.
    """
    min_wb = ((32 * K_aligned + NPU_CBUF_BANK_SIZE // 2)
              + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
    if min_wb < 1:
        min_wb = 1
    max_fd_banks = NPU_CBUF_BANKS - min_wb
    if max_fd_banks > NPU_CBUF_BANKS - 1:
        max_fd_banks = NPU_CBUF_BANKS - 1
    if max_fd_banks < 1:
        max_fd_banks = 1
    max_pad_m = (max_fd_banks * NPU_CBUF_BANK_SIZE) // (K_aligned * 2)
    m_tile = (max_pad_m // 4) * 4
    if m_tile < 4:
        m_tile = 4
    return m_tile


def apply_pc_chaining(regcmd_buf, all_regcmd, n_tiles):
    """Apply PC chaining to consecutive regcmd blobs.

    This is the centralized PC chaining logic. All sites that do PC chaining
    should use this function instead of duplicating the loop.

    Parameters
    ----------
    regcmd_buf : Buffer
        The DMA buffer containing regcmds.
    all_regcmd : numpy array
        Array of uint64 regcmds, shape (n_tiles * REGCMD_COUNT,).
    n_tiles : int
        Number of tiles to chain.

    Returns
    -------
    numpy array
        The all_regcmd array (modified in place, returned for convenience).

    Example
    -------
    >>> # Old way:
    >>> for i in range(n_tiles - 1):
    ...     ops = all_regcmd[i * REGCMD_COUNT : (i + 1) * REGCMD_COUNT]
    ...     patch_pc_chain(ops, regcmd_buf.dma_addr + (i + 1) * REGCMD_BYTES)
    >>>
    >>> # New way:
    >>> apply_pc_chaining(regcmd_buf, all_regcmd, n_tiles)
    """
    REGCMD_BYTES = REGCMD_COUNT * 8
    for i in range(n_tiles - 1):
        ops = all_regcmd[i * REGCMD_COUNT : (i + 1) * REGCMD_COUNT]
        next_addr = regcmd_buf.dma_addr + (i + 1) * REGCMD_BYTES
        patch_pc_chain(ops, next_addr)
    return all_regcmd


# ---------------------------------------------------------------------------
# Strategy classes: New API
# ---------------------------------------------------------------------------

class TilingStrategy:
    """Base class for tiling strategies.

    A tiling strategy encapsulates:
    1. How to compute tile sizes
    2. How many tiles are needed
    3. How to apply PC chaining

    Subclasses implement specific tiling dimensions (M, N, etc.).
    """

    def __init__(self, total_size, tile_size, max_per_submit=None):
        """Initialize tiling strategy.

        Parameters
        ----------
        total_size : int
            Total size of the dimension to tile.
        tile_size : int
            Size of each tile.
        max_per_submit : int, optional
            Maximum tiles per hardware submit (default: tile_size).
        """
        self.total_size = total_size
        self.tile_size = tile_size
        self.max_per_submit = max_per_submit or tile_size

    @property
    def n_tiles(self):
        """Number of tiles needed."""
        return (self.total_size + self.tile_size - 1) // self.tile_size

    def apply_chaining(self, regcmd_buf, all_regcmd):
        """Apply PC chaining to regcmds.

        Parameters
        ----------
        regcmd_buf : Buffer
            DMA buffer containing regcmds.
        all_regcmd : numpy array
            Array of regcmds, shape (n_tiles * REGCMD_COUNT,).

        Returns
        -------
        numpy array
            The same array with PC chaining applied.
        """
        apply_pc_chaining(regcmd_buf, all_regcmd, self.n_tiles)
        return all_regcmd


class MTilingStrategy(TilingStrategy):
    """M-tiling strategy for batch/sequence dimension.

    M-tiling splits the batch/sequence dimension (M) into tiles based on
    CBUF constraints. Uses hardware-specific formula from _compute_m_tile.

    PC chaining requires uniform M across all tiles (hardware constraint).

    Example
    -------
    >>> strategy = MTilingStrategy(M=128, K_aligned=768, Mp=128)
    >>> print(f"Tile size: {strategy.tile_size}, Tiles: {strategy.n_tiles}")
    >>>
    >>> # In execution loop:
    >>> for tile_idx in range(strategy.n_tiles):
    ...     m_off = tile_idx * strategy.tile_size
    ...     M_actual = min(M - m_off, strategy.tile_size)
    ...     # ... process tile ...
    >>>
    >>> # After generating all regcmds:
    >>> strategy.apply_chaining(regcmd_buf, all_regcmd)
    """

    def __init__(self, M, K_aligned, Mp=None):
        """Initialize M-tiling strategy.

        Parameters
        ----------
        M : int
            Total M dimension (batch/sequence size).
        K_aligned : int
            K dimension aligned to 32.
        Mp : int, optional
            Padded M (if None, computed as pad_m(M)).
        """
        self.M = M
        self.K_aligned = K_aligned
        self._Mp_input = Mp  # Store input Mp separately

        # Compute tile size using hardware-specific formula
        tile_size = _compute_m_tile(K_aligned)

        # Cap tile size at Mp (or padded M if Mp not provided)
        actual_mp = Mp if Mp is not None else pad_m(M)
        if tile_size > actual_mp:
            tile_size = actual_mp

        super().__init__(
            total_size=M,
            tile_size=tile_size,
        )

    @property
    def Mp(self):
        """Padded total M (for buffer allocation)."""
        return self._Mp_input if self._Mp_input is not None else pad_m(self.M)

    @property
    def Mp_tile(self):
        """Padded tile size (for buffer allocation)."""
        return pad_m(self.tile_size)


class NTilingStrategy(TilingStrategy):
    """N-tiling strategy for output channel dimension.

    N-tiling splits the output channel dimension (N) into chunks of at most
    NPU_MAX_N_PER_SUBMIT (8192). Each tile is submitted independently but
    chained via PC for single submission.

    Example
    -------
    >>> strategy = NTilingStrategy(N=4096)
    >>> print(f"Tile size: {strategy.tile_size}, Tiles: {strategy.n_tiles}")
    >>>
    >>> # After generating regcmds for all N-tiles:
    >>> strategy.apply_chaining(regcmd_buf, all_regcmd)
    """

    def __init__(self, N):
        """Initialize N-tiling strategy.

        Parameters
        ----------
        N : int
            Total N dimension (output channels).
        """
        super().__init__(
            total_size=N,
            tile_size=NPU_MAX_N_PER_SUBMIT,
        )


# ---------------------------------------------------------------------------
# Helper: Create strategy from dimensions (convenience)
# ---------------------------------------------------------------------------

def create_tiling_strategy(M=None, K_aligned=None, N=None, Mp=None):
    """Convenience function to create appropriate tiling strategy.

    Parameters
    ----------
    M : int, optional
        M dimension (for M-tiling).
    K_aligned : int, optional
        Aligned K dimension (required for M-tiling).
    N : int, optional
        N dimension (for N-tiling).
    Mp : int, optional
        Padded M (for M-tiling).

    Returns
    -------
    TilingStrategy
        Either MTilingStrategy or NTilingStrategy.

    Raises
    ------
    ValueError
        If neither M nor N is provided.

    Examples
    --------
    >>> # M-tiling (for sequence/batch dimension)
    >>> strategy = create_tiling_strategy(M=128, K_aligned=768)
    >>>
    >>> # N-tiling (for output channels)
    >>> strategy = create_tiling_strategy(N=4096)
    """
    if M is not None:
        if K_aligned is None:
            raise ValueError("K_aligned required for M-tiling")
        return MTilingStrategy(M, K_aligned, Mp)
    elif N is not None:
        return NTilingStrategy(N)
    else:
        raise ValueError("Must provide either M or N")
