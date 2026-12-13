"""CUDA implementation of the experiment's signed32 prefix-memory protocol."""

import torch

from spikingjelly.logger import logger

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError as error:
    logger.info("P3 prefix-memory Triton unavailable: {}", error)
    raise ImportError("CUDA Delta event memory requires Triton") from error


@triton.jit
def _key_sum(x, BK: tl.constexpr, BV: tl.constexpr):
    if BK >= 128:
        x = tl.sum(tl.reshape(x, (64, 2, BV)), 1)
    if BK >= 64:
        x = tl.sum(tl.reshape(x, (32, 2, BV)), 1)
    if BK >= 32:
        x = tl.sum(tl.reshape(x, (16, 2, BV)), 1)
    if BK >= 16:
        x = tl.sum(tl.reshape(x, (8, 2, BV)), 1)
    if BK >= 8:
        x = tl.sum(tl.reshape(x, (4, 2, BV)), 1)
    if BK >= 4:
        x = tl.sum(tl.reshape(x, (2, 2, BV)), 1)
    if BK >= 2:
        x = tl.sum(tl.reshape(x, (1, 2, BV)), 1)
    return tl.reshape(x, (BV,))


@triton.jit
def _signed_digit_product(
    count,
    memory,
    theta,
    BK: tl.constexpr,
    BV: tl.constexpr,
    REDUCE_KEYS: tl.constexpr,
    POSITIONS: tl.constexpr = 16,
):
    remaining = tl.abs(count).to(tl.int32)
    sign = tl.where(count < 0.0, -1, 1)
    frozen = memory * theta[:, None]
    if REDUCE_KEYS:
        output = tl.full((BV,), 0.0, tl.float32)
    else:
        output = tl.full((BK, BV), 0.0, tl.float32)
    for bit in tl.static_range(POSITIONS):
        digit = tl.where((remaining & 1) != 0, 2 - (remaining & 3), 0)
        event = digit * sign
        selected = tl.where(event[:, None] > 0, frozen, 0.0) - tl.where(
            event[:, None] < 0, frozen, 0.0
        )
        if REDUCE_KEYS:
            output += _key_sum(selected, BK, BV) * (1 << bit)
        else:
            output += selected * (1 << bit)
        remaining = (remaining - digit) >> 1
    return output


@triton.jit
def _query_readout(
    q,
    memory,
    theta,
    BITS: tl.constexpr,
    EXPANDED: tl.constexpr,
    SIGNED_DIGITS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    if BITS == 0:
        return _key_sum(q[:, None] * memory, BK, BV)
    else:
        bound: tl.constexpr = 1 << (BITS - 1)
        count = tl.minimum(
            tl.maximum(tl.floor(tl.div_rn(q, theta) + 0.5), -bound), bound - 1
        )
        if SIGNED_DIGITS:
            return _signed_digit_product(count, memory, theta, BK, BV, True)
        if EXPANDED:
            magnitude = tl.abs(count).to(tl.int32)
            frozen = memory * theta[:, None]
            signed = tl.where(count[:, None] < 0.0, -frozen, frozen)
            output = tl.full((BV,), 0.0, tl.float32)
            for bit in tl.static_range(BITS):
                event = ((magnitude >> bit) & 1) != 0
                output += _key_sum(tl.where(event[:, None], signed, 0.0), BK, BV) * (
                    1 << bit
                )
            return output
        return _key_sum((count * theta)[:, None] * memory, BK, BV)


@triton.jit
def _current_kernel(
    Q,
    K,
    V,
    A,
    B,
    QS,
    KS,
    GQ,
    GK,
    OUT,
    LENGTH: tl.constexpr,
    HEADS: tl.constexpr,
    KEYS: tl.constexpr,
    VALUES: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    READOUT_BITS: tl.constexpr,
    EXPANDED: tl.constexpr,
    SIGNED_DIGITS: tl.constexpr,
    KEY_PREDICT: tl.constexpr,
    KEY_WRITE: tl.constexpr,
    FACTORED: tl.constexpr,
    FACTORED_SIGNED: tl.constexpr,
    FACTORED_POSITIONS: tl.constexpr,
):
    program = tl.program_id(0)
    head = program % HEADS
    sample = program // HEADS
    kk = tl.arange(0, BK)
    vv = tl.program_id(1) * BV + tl.arange(0, BV)
    state = tl.full((BK, BV), 0.0, tl.float32)
    if READOUT_BITS > 0 or FACTORED_SIGNED:
        qscale = tl.load(QS + head * KEYS + kk, kk < KEYS, 1.0)
    else:
        qscale = tl.full((BK,), 1.0, tl.float32)
    if (KEY_PREDICT or KEY_WRITE) or FACTORED_SIGNED:
        kscale = tl.load(KS + head * KEYS + kk, kk < KEYS, 1.0)
    for position in range(LENGTH):
        base = (sample * LENGTH + position) * HEADS + head
        q = tl.load(Q + base * KEYS + kk, kk < KEYS, 0.0)
        key = tl.load(K + base * KEYS + kk, kk < KEYS, 0.0)
        value = tl.load(V + base * VALUES + vv, vv < VALUES, 0.0)
        alpha = tl.load(A + base)
        beta = tl.load(B + base)
        if FACTORED:
            gq = tl.load(GQ + base)
            gk = tl.load(GK + base)
            decay = state * alpha
            if FACTORED_SIGNED:
                kcount = tl.div_rn(key, kscale)
                prediction = _signed_digit_product(
                    kcount, decay, kscale, BK, BV, True, FACTORED_POSITIONS
                )
            else:
                prediction = _key_sum(key[:, None] * decay, BK, BV)
            innovation = (value - gk * prediction) * beta
            scaled = gk * innovation
            if FACTORED_SIGNED:
                write = _signed_digit_product(
                    kcount,
                    tl.broadcast_to(scaled[None, :], (BK, BV)),
                    kscale,
                    BK,
                    BV,
                    False,
                    FACTORED_POSITIONS,
                )
            else:
                write = key[:, None] * scaled[None, :]
            state = decay + write
            if FACTORED_SIGNED:
                output = _signed_digit_product(
                    tl.div_rn(q, qscale),
                    state,
                    qscale,
                    BK,
                    BV,
                    True,
                    FACTORED_POSITIONS,
                )
            else:
                output = _key_sum(q[:, None] * state, BK, BV)
            tl.store(OUT + base * VALUES + vv, gq * output, vv < VALUES)
        else:
            if KEY_PREDICT or KEY_WRITE:
                coded = (
                    tl.minimum(
                        tl.maximum(tl.floor(tl.div_rn(key, kscale) + 0.5), -32768.0),
                        32767.0,
                    )
                    * kscale
                )
            if KEY_PREDICT:
                predict_key = coded
            else:
                predict_key = key
            if KEY_WRITE:
                write_key = coded
            else:
                write_key = key
            decay = state * alpha
            residual = value - _key_sum(predict_key[:, None] * decay, BK, BV)
            innovation = residual * beta
            state = decay + write_key[:, None] * innovation[None, :]
            output = _query_readout(
                q, state, qscale, READOUT_BITS, EXPANDED, SIGNED_DIGITS, BK, BV
            )
            tl.store(OUT + base * VALUES + vv, output, vv < VALUES)


def current(core, currents, *, qk_gains=None):
    """Each pulse sample scans its own token recurrence without prefix tables."""
    temporal = currents[0].ndim == 5
    query, key, value, alpha, beta = (x.contiguous() for x in currents)
    bits = 0
    if core.readout is not None:
        encoded, bits = core.readout.kernel_query(query, time_major=temporal)
        if (
            encoded.shape != query.shape
            or encoded.dtype != torch.float32
            or encoded.device != query.device
            or type(bits) is not int
            or bits not in (0, *range(2, 17))
        ):
            raise ValueError(
                "Current CUDA readout encoding must preserve Float32 geometry and declared bits"
            )
        query = encoded.contiguous()
    if not temporal:
        query, key, value, alpha, beta = (
            x.unsqueeze(0) for x in (query, key, value, alpha, beta)
        )
    ticks, batch, length, heads, keys = query.shape
    values = value.shape[-1]
    output = torch.empty(
        ticks, batch, length, heads, values, device=query.device, dtype=torch.float32
    )
    bv = min(16, triton.next_power_of_2(values))
    signed = core.qk_factorization == "signed-digits"
    compiled = _current_kernel[(ticks * batch * heads, triton.cdiv(values, bv))](
        query,
        key,
        value,
        alpha,
        beta,
        core.query_word_scale.contiguous()
        if signed
        else core.readout.scale.contiguous()
        if core.readout is not None
        else core.memory_scale,
        core.key_word_scale.contiguous()
        if signed
        else core.key_scale.contiguous()
        if core.key_ports
        else core.memory_scale,
        qk_gains[0].contiguous() if qk_gains is not None else core.memory_scale,
        qk_gains[1].contiguous() if qk_gains is not None else core.memory_scale,
        output,
        length,
        heads,
        keys,
        values,
        triton.next_power_of_2(keys),
        bv,
        bits,
        core.readout.temporal if core.readout is not None else False,
        core.readout.signed_digits if core.readout is not None else False,
        "predict" in core.key_ports,
        "write" in core.key_ports,
        core.qk_factorization is not None,
        signed,
        core.qk_word_positions,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    core.kernel_info = {
        "name": compiled.name,
        "registers_per_thread": compiled.n_regs,
        "factored_digit_positions": core.qk_word_positions if signed else 0,
    }
    return output if temporal else output[0]


@triton.jit
def _bif(current, voltage, count, scale):
    voltage = voltage + tl.div_rn(current, scale)
    count = libdevice.rint(count)
    pos = (voltage >= 1.0) & (count < 15.0)
    neg = (voltage < 0.0) & (count > -16.0)
    event = pos.to(tl.float32) - neg.to(tl.float32)
    return voltage - pos.to(tl.float32) + neg.to(tl.float32), count + event, event


@triton.jit
def _matrix_trace(
    P,
    role: tl.constexpr,
    j,
    current,
    event,
    decoded,
    kv,
    mask,
    bh,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    POSITIONS,
    NTRACE: tl.constexpr,
):
    for index in tl.static_range(NTRACE):
        if j == tl.load(POSITIONS + index):
            base = ((role * 3 * NTRACE + index) * B * H + bh) * K * V
            stride = NTRACE * B * H * K * V
            tl.store(P + base + kv, current, mask)
            tl.store(P + base + stride + kv, event, mask)
            tl.store(P + base + 2 * stride + kv, decoded, mask)


@triton.jit
def _vector_trace(
    P,
    role: tl.constexpr,
    j,
    current,
    event,
    decoded,
    vv,
    mask,
    bh,
    B: tl.constexpr,
    H: tl.constexpr,
    V: tl.constexpr,
    POSITIONS,
    NTRACE: tl.constexpr,
):
    for index in tl.static_range(NTRACE):
        if j == tl.load(POSITIONS + index):
            base = ((role * 3 * NTRACE + index) * B * H + bh) * V
            stride = NTRACE * B * H * V
            tl.store(P + base + vv, current, mask)
            tl.store(P + base + stride + vv, event, mask)
            tl.store(P + base + 2 * stride + vv, decoded, mask)


@triton.jit
def _kernel(
    Q,
    KP,
    KW,
    DKW,
    VP,
    A,
    BETA,
    DQ,
    DK,
    DV,
    DA,
    DB,
    SM,
    SR,
    SU,
    SW,
    WC,
    SQ,
    DQSTATE,
    DC,
    MQ,
    MC,
    RQ,
    RC,
    UQ,
    UC,
    Y,
    SCRATCH,
    TM,
    TV,
    POSITIONS,
    L: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    ENCODE_MEMORY: tl.constexpr,
    ENCODE_RESIDUAL: tl.constexpr,
    ENCODE_INNOVATION: tl.constexpr,
    WRITE_INNOVATION: tl.constexpr,
    TRACE: tl.constexpr,
    NTRACE: tl.constexpr,
    READOUT_BITS: tl.constexpr,
    READOUT_EXPANDED: tl.constexpr,
    READOUT_SIGNED_DIGITS: tl.constexpr,
):
    program = tl.program_id(0)
    tiles = triton.cdiv(V, BV)
    bh = program // tiles
    tile = program % tiles
    b = bh // H
    h = bh % H
    kk = tl.arange(0, BK)
    vv = tile * BV + tl.arange(0, BV)
    kv = kk[:, None] * V + vv[None, :]
    valid = (kk[:, None] < K) & (vv[None, :] < V)
    valid_v = vv < V
    scale = tl.load(SM + h * K * V + kv, valid, 1.0)
    residual_scale = tl.load(SR + h * V + vv, valid_v, 1.0)
    innovation_scale = tl.load(SU + h * V + vv, valid_v, 1.0)
    for j in range(L):
        matrix = ((j * B + b) * H + h) * K * V + kv
        vector = ((j * B + b) * H + h) * V + vv
        source_k = ((b * L + j) * H + h) * K + kk
        gate = (b * L + j) * H + h
        alpha = tl.load(A + gate)
        dalpha = tl.load(DA + gate)
        previous_count = tl.load(MC + matrix - B * H * K * V, valid & (j > 0), 0.0)
        previous_code = tl.load(SCRATCH + bh * K * V + kv, valid & (j > 0), 0).to(
            tl.float32
        )
        previous = previous_count * scale if ENCODE_MEMORY else previous_count
        previous_event = previous_code * scale if ENCODE_MEMORY else previous_code
        ddecay = previous_event * (alpha - dalpha) + previous * dalpha
        dcold = tl.load(DC + matrix, valid, 0.0)
        if ENCODE_MEMORY:
            dvold = tl.load(DQSTATE + matrix, valid, 0.5)
            dvoltage, dcount, dcode = _bif(ddecay, dvold, dcold, scale)
            decay = dcount * scale
            decay_event = dcode * scale
            tl.store(DQSTATE + matrix, dvoltage, valid)
            tl.store(DC + matrix, dcount, valid)
        else:
            decay = dcold + ddecay
            decay_event = ddecay
            tl.store(DC + matrix, decay, valid)
        if TRACE:
            _matrix_trace(
                TM,
                0,
                j,
                ddecay,
                decay_event,
                decay,
                kv,
                valid,
                bh,
                B,
                H,
                K,
                V,
                POSITIONS,
                NTRACE,
            )
        k = tl.load(KP + source_k, kk < K, 0.0)
        dk = tl.load(DK + source_k, kk < K, 0.0)
        read = _key_sum(dk[:, None] * (decay - decay_event), BK, BV) + _key_sum(
            k[:, None] * decay_event, BK, BV
        )
        dv = tl.load(DV + ((b * L + j) * H + h) * V + vv, valid_v, 0.0)
        dresidual = dv - read
        rc = tl.load(RC + vector, valid_v, 0.0)
        if ENCODE_RESIDUAL:
            rq = tl.load(RQ + vector, valid_v, 0.5)
            rqnext, rcnext, rcode = _bif(dresidual, rq, rc, residual_scale)
            residual = rcnext * residual_scale
            residual_event = rcode * residual_scale
            tl.store(RQ + vector, rqnext, valid_v)
            tl.store(RC + vector, rcnext, valid_v)
        else:
            residual = rc + dresidual
            residual_event = dresidual
            tl.store(RC + vector, residual, valid_v)
        if TRACE:
            _vector_trace(
                TV,
                0,
                j,
                dresidual,
                residual_event,
                residual,
                vv,
                valid_v,
                bh,
                B,
                H,
                V,
                POSITIONS,
                NTRACE,
            )
        beta = tl.load(BETA + gate)
        dbeta = tl.load(DB + gate)
        du = residual_event * (beta - dbeta) + residual * dbeta
        uc = tl.load(UC + vector, valid_v, 0.0)
        if ENCODE_INNOVATION:
            uq = tl.load(UQ + vector, valid_v, 0.5)
            uqnext, ucnext, ucode = _bif(du, uq, uc, innovation_scale)
            innovation = ucnext * innovation_scale
            innovation_event = ucode * innovation_scale
            tl.store(UQ + vector, uqnext, valid_v)
            tl.store(UC + vector, ucnext, valid_v)
        else:
            innovation = uc + du
            innovation_event = du
            tl.store(UC + vector, innovation, valid_v)
        if TRACE:
            _vector_trace(
                TV,
                1,
                j,
                du,
                innovation_event,
                innovation,
                vv,
                valid_v,
                bh,
                B,
                H,
                V,
                POSITIONS,
                NTRACE,
            )
        wk = tl.load(KW + source_k, kk < K, 0.0)
        dwk = tl.load(DKW + source_k, kk < K, 0.0)
        if WRITE_INNOVATION:
            theta_write = tl.load(SW + h * V + vv, valid_v, 1.0)
            count_write = tl.minimum(
                tl.maximum(tl.floor(innovation / theta_write + 0.5), -32768.0), 32767.0
            )
            previous_write = tl.load(WC + vector, valid_v, 0.0)
            innovation = count_write * theta_write
            innovation_event = innovation - previous_write * theta_write
        write = (
            dwk[:, None] * (innovation - innovation_event)[None, :]
            + wk[:, None] * innovation_event[None, :]
        )
        dmemory = decay_event + write
        mc = tl.load(MC + matrix, valid, 0.0)
        if ENCODE_MEMORY:
            mq = tl.load(MQ + matrix, valid, 0.5)
            mqnext, mcnext, mcode = _bif(dmemory, mq, mc, scale)
            memory = mcnext * scale
            memory_event = mcode * scale
            tl.store(MQ + matrix, mqnext, valid)
            tl.store(MC + matrix, mcnext, valid)
            tl.store(SCRATCH + bh * K * V + kv, mcode.to(tl.int8), valid)
        else:
            memory = mc + dmemory
            memory_event = dmemory
            tl.store(MC + matrix, memory, valid)
            tl.store(SCRATCH + bh * K * V + kv, dmemory, valid)
        if TRACE:
            _matrix_trace(
                TM,
                1,
                j,
                dmemory,
                memory_event,
                memory,
                kv,
                valid,
                bh,
                B,
                H,
                K,
                V,
                POSITIONS,
                NTRACE,
            )
        q = tl.load(Q + source_k, kk < K, 0.0)
        if READOUT_BITS >= 0:
            theta = tl.load(SQ + h * K + kk, kk < K, 1.0)
            y = _query_readout(
                q,
                memory,
                theta,
                READOUT_BITS,
                READOUT_EXPANDED,
                READOUT_SIGNED_DIGITS,
                BK,
                BV,
            )
        else:
            dq = tl.load(DQ + source_k, kk < K, 0.0)
            dy = _key_sum(dq[:, None] * (memory - memory_event), BK, BV) + _key_sum(
                q[:, None] * memory_event, BK, BV
            )
            y = tl.load(Y + vector, valid_v, 0.0) + dy
        tl.store(Y + vector, y, valid_v)
        tl.debug_barrier()
        if WRITE_INNOVATION:
            # Every warp must consume the old word before any warp commits its replacement.
            tl.store(WC + vector, count_write, valid_v)


@triton.jit
def _sequence_kernel(
    Q,
    KP,
    VALUE,
    A,
    BETA,
    DQ,
    DK,
    DV,
    DA,
    DB,
    SM,
    SR,
    SU,
    SQ,
    DQSTATE,
    DC,
    MQ,
    MC,
    RQ,
    RC,
    UQ,
    UC,
    Y,
    PREFIX_COUNT,
    PREFIX_EVENT,
    OUT,
    T: tl.constexpr,
    L: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    ENCODE_MEMORY: tl.constexpr,
    ENCODE_RESIDUAL: tl.constexpr,
    ENCODE_INNOVATION: tl.constexpr,
    READOUT_BITS: tl.constexpr,
    READOUT_EXPANDED: tl.constexpr,
    READOUT_SIGNED_DIGITS: tl.constexpr,
):
    program = tl.program_id(0)
    tiles = triton.cdiv(V, BV)
    bh = program // tiles
    b = bh // H
    h = bh % H
    vv = (program % tiles) * BV + tl.arange(0, BV)
    kk = tl.arange(0, BK)
    kv = kk[:, None] * V + vv[None, :]
    valid = (kk[:, None] < K) & (vv[None, :] < V)
    valid_v = vv < V
    scale = tl.load(SM + h * K * V + kv, valid, 1.0)
    sr = tl.load(SR + h * V + vv, valid_v, 1.0)
    su = tl.load(SU + h * V + vv, valid_v, 1.0)
    for position in range(L):
        matrix = ((position * B + b) * H + h) * K * V + kv
        vector = ((position * B + b) * H + h) * V + vv
        dc = tl.load(DC + matrix, valid, 0.0)
        mc = tl.load(MC + matrix, valid, 0.0)
        rc = tl.load(RC + vector, valid_v, 0.0)
        uc = tl.load(UC + vector, valid_v, 0.0)
        y = tl.load(Y + vector, valid_v, 0.0)
        if ENCODE_MEMORY:
            dqstate = tl.load(DQSTATE + matrix, valid, 0.5)
            mq = tl.load(MQ + matrix, valid, 0.5)
        if ENCODE_RESIDUAL:
            rq = tl.load(RQ + vector, valid_v, 0.5)
        if ENCODE_INNOVATION:
            uq = tl.load(UQ + vector, valid_v, 0.5)
        for tick in range(T):
            prefix = ((tick * B + b) * H + h) * K * V + kv
            previous_count = tl.load(PREFIX_COUNT + prefix, valid & (position > 0), 0.0)
            previous_code = tl.load(
                PREFIX_EVENT + prefix, valid & (position > 0), 0
            ).to(tl.float32)
            previous = previous_count * scale if ENCODE_MEMORY else previous_count
            previous_event = previous_code * scale if ENCODE_MEMORY else previous_code
            gate = ((tick * B + b) * L + position) * H + h
            a = tl.load(A + gate)
            da = tl.load(DA + gate)
            ddecay = previous_event * (a - da) + previous * da
            if ENCODE_MEMORY:
                dqstate, dc, dcode = _bif(ddecay, dqstate, dc, scale)
                decay = dc * scale
                decay_event = dcode * scale
            else:
                dc = dc + ddecay
                decay = dc
                decay_event = ddecay
            source_k = ((tick * B + b) * L + position) * H * K + h * K + kk
            k = tl.load(KP + source_k, kk < K, 0.0)
            dk = tl.load(DK + source_k, kk < K, 0.0)
            read = _key_sum(dk[:, None] * (decay - decay_event), BK, BV) + _key_sum(
                k[:, None] * decay_event, BK, BV
            )
            source_v = ((tick * B + b) * L + position) * H * V + h * V + vv
            dv = tl.load(DV + source_v, valid_v, 0.0)
            dr = dv - read
            if ENCODE_RESIDUAL:
                rq, rc, rcode = _bif(dr, rq, rc, sr)
                residual = rc * sr
                residual_event = rcode * sr
            else:
                rc = rc + dr
                residual = rc
                residual_event = dr
            beta = tl.load(BETA + gate)
            db = tl.load(DB + gate)
            du = residual_event * (beta - db) + residual * db
            if ENCODE_INNOVATION:
                uq, uc, ucode = _bif(du, uq, uc, su)
                innovation = uc * su
                innovation_event = ucode * su
            else:
                uc = uc + du
                innovation = uc
                innovation_event = du
            write = (
                dk[:, None] * (innovation - innovation_event)[None, :]
                + k[:, None] * innovation_event[None, :]
            )
            dmemory = decay_event + write
            if ENCODE_MEMORY:
                mq, mc, mcode = _bif(dmemory, mq, mc, scale)
                memory = mc * scale
                memory_event = mcode * scale
                tl.store(PREFIX_EVENT + prefix, mcode.to(tl.int8), valid)
            else:
                mc = mc + dmemory
                memory = mc
                memory_event = dmemory
                tl.store(PREFIX_EVENT + prefix, dmemory, valid)
            tl.store(PREFIX_COUNT + prefix, mc, valid)
            q = tl.load(Q + source_k, kk < K, 0.0)
            if READOUT_BITS >= 0:
                theta = tl.load(SQ + h * K + kk, kk < K, 1.0)
                y = _query_readout(
                    q,
                    memory,
                    theta,
                    READOUT_BITS,
                    READOUT_EXPANDED,
                    READOUT_SIGNED_DIGITS,
                    BK,
                    BV,
                )
            else:
                dq = tl.load(DQ + source_k, kk < K, 0.0)
                dy = _key_sum(dq[:, None] * (memory - memory_event), BK, BV) + _key_sum(
                    q[:, None] * memory_event, BK, BV
                )
                y = y + dy
            tl.store(OUT + source_v, y, valid_v)
        tl.store(DC + matrix, dc, valid)
        tl.store(MC + matrix, mc, valid)
        tl.store(RC + vector, rc, valid_v)
        tl.store(UC + vector, uc, valid_v)
        tl.store(Y + vector, y, valid_v)
        if ENCODE_MEMORY:
            tl.store(DQSTATE + matrix, dqstate, valid)
            tl.store(MQ + matrix, mq, valid)
        if ENCODE_RESIDUAL:
            tl.store(RQ + vector, rq, valid_v)
        if ENCODE_INNOVATION:
            tl.store(UQ + vector, uq, valid_v)
        tl.debug_barrier()


@triton.jit
def _projection_prefix_kernel(
    X,
    INITIAL,
    OUT,
    T: tl.constexpr,
    N: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N
    if HAS_INITIAL:
        total = tl.load(INITIAL + index, valid, 0.0)
        start = 0
    else:
        total = tl.load(X + index, valid, 0.0)
        tl.store(OUT + index, total, valid)
        start = 1
    for tick in range(start, T):
        total = total + tl.load(X + tick * N + index, valid, 0.0)
        tl.store(OUT + tick * N + index, total, valid)


def projection_prefix(increments, initial):
    increments = increments.contiguous()
    output = torch.empty_like(increments)
    elements = increments[0].numel()
    _projection_prefix_kernel[(triton.cdiv(elements, 256),)](
        increments,
        increments if initial is None else initial.contiguous(),
        output,
        increments.shape[0],
        elements,
        initial is not None,
        256,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


def sequence(core, currents, events):
    query, key, value, alpha, beta = (x.contiguous() for x in currents)
    dq, dk, dv, da, db = (x.contiguous() for x in events)
    readout_bits = -1
    if core.readout is not None:
        query, readout_bits = core.readout.kernel_query(query, time_major=True)
    ticks, batch, length, heads, keys = query.shape
    values = value.shape[-1]
    if keys > 128 or values > 128:
        raise ValueError("Experimental fused Delta memory supports dimensions up to128")
    prefix_count = torch.empty(
        ticks, batch, heads, keys, values, device=query.device, dtype=torch.float32
    )
    prefix_event = torch.empty_like(
        prefix_count,
        dtype=torch.int8 if "memory" in core.encoded_roles else torch.float32,
    )
    output = torch.empty(
        ticks, batch, length, heads, values, device=query.device, dtype=torch.float32
    )
    bv = min(16, triton.next_power_of_2(values))
    bk = triton.next_power_of_2(keys)
    compiled = _sequence_kernel[(batch * heads * triton.cdiv(values, bv),)](
        query,
        key,
        value,
        alpha,
        beta,
        dq,
        dk,
        dv,
        da,
        db,
        core.memory_scale,
        core.residual_scale,
        core.innovation_scale,
        core.readout.scale if core.readout is not None else core.memory_scale,
        core.decay_voltage
        if "decay" in core.encoded_roles
        else core.port_storage("decay"),
        core.port_storage("decay"),
        core.memory_voltage
        if "memory" in core.encoded_roles
        else core.port_storage("memory"),
        core.port_storage("memory"),
        core.residual_voltage
        if "residual" in core.encoded_roles
        else core.port_storage("residual"),
        core.port_storage("residual"),
        core.innovation_voltage
        if "innovation" in core.encoded_roles
        else core.port_storage("innovation"),
        core.port_storage("innovation"),
        core.output_current,
        prefix_count,
        prefix_event,
        output,
        ticks,
        length,
        batch,
        heads,
        keys,
        values,
        bk,
        bv,
        "memory" in core.encoded_roles,
        "residual" in core.encoded_roles,
        "innovation" in core.encoded_roles,
        readout_bits,
        core.readout.temporal if core.readout is not None else False,
        core.readout.signed_digits if core.readout is not None else False,
        num_warps=4,
        enable_fp_fusion=False,
        num_stages=1,
    )
    core.kernel_info = {"name": compiled.name, "registers_per_thread": compiled.n_regs}
    return output


def step(core, currents, events):
    query, key, value, alpha, beta = (x.contiguous() for x in currents)
    dq, dk, dv, da, db = (x.contiguous() for x in events)
    readout_bits = -1
    if core.readout is not None:
        query, readout_bits = core.readout.kernel_query(query)
    key, dk, write_key, write_dk = core.step_keys(key, dk)
    batch, length, heads, keys = query.shape
    values = value.shape[-1]
    if keys > 128 or values > 128:
        raise ValueError("Experimental fused Delta memory supports dimensions up to128")
    requested = ()
    if (
        core.event_observer is not None
        or core.current_observer is not None
        or core.product_observer is not None
    ):
        requested = (
            tuple(range(length))
            if core.trace_positions is None
            else tuple(core.trace_positions)
        )
        if len(set(requested)) != len(requested) or any(
            not 0 <= p < length for p in requested
        ):
            raise ValueError("Invalid Delta memory trace positions")
    positions = tuple(
        sorted(
            set(requested)
            | (
                {p - 1 for p in requested if p > 0}
                if core.product_observer is not None
                else set()
            )
        )
    )
    trace = bool(positions)
    previous_write_code = (
        core.write_innovation_count.clone()
        if core.write_innovation_scale is not None and core.product_observer is not None
        else None
    )
    if trace:
        elements = 6 * len(positions) * batch * heads * (keys * values + values)
        if elements * 4 > 64 * 2**20:
            raise ValueError(
                "Select fewer trace_positions;full prefix debug buffers exceed64MiB"
            )
        tm = torch.empty(
            2,
            3,
            len(positions),
            batch,
            heads,
            keys,
            values,
            device=query.device,
            dtype=torch.float32,
        )
        tv = torch.empty(
            2,
            3,
            len(positions),
            batch,
            heads,
            values,
            device=query.device,
            dtype=torch.float32,
        )
    else:
        tm = tv = core.output_current
    position_tensor = (
        torch.tensor(positions, device=query.device, dtype=torch.int32)
        if trace
        else core.output_current
    )
    scratch = torch.empty(
        batch,
        heads,
        keys,
        values,
        device=query.device,
        dtype=torch.int8 if "memory" in core.encoded_roles else torch.float32,
    )
    bv = min(32, triton.next_power_of_2(values))
    bk = triton.next_power_of_2(keys)
    compiled = _kernel[(batch * heads * triton.cdiv(values, bv),)](
        query,
        key,
        write_key,
        write_dk,
        value,
        alpha,
        beta,
        dq,
        dk,
        dv,
        da,
        db,
        core.memory_scale,
        core.residual_scale,
        core.innovation_scale,
        core.write_innovation_scale
        if core.write_innovation_scale is not None
        else core.innovation_scale,
        core.write_innovation_count
        if core.write_innovation_scale is not None
        else core.output_current,
        core.readout.scale if core.readout is not None else core.memory_scale,
        core.decay_voltage
        if "decay" in core.encoded_roles
        else core.port_storage("decay"),
        core.port_storage("decay"),
        core.memory_voltage
        if "memory" in core.encoded_roles
        else core.port_storage("memory"),
        core.port_storage("memory"),
        core.residual_voltage
        if "residual" in core.encoded_roles
        else core.port_storage("residual"),
        core.port_storage("residual"),
        core.innovation_voltage
        if "innovation" in core.encoded_roles
        else core.port_storage("innovation"),
        core.port_storage("innovation"),
        core.output_current,
        scratch,
        tm,
        tv,
        position_tensor,
        length,
        batch,
        heads,
        keys,
        values,
        bk,
        bv,
        "memory" in core.encoded_roles,
        "residual" in core.encoded_roles,
        "innovation" in core.encoded_roles,
        core.write_innovation_scale is not None,
        trace,
        len(positions),
        readout_bits,
        core.readout.temporal if core.readout is not None else False,
        core.readout.signed_digits if core.readout is not None else False,
        num_warps=4,
        enable_fp_fusion=False,
        num_stages=1,
    )
    core.kernel_info = {"name": compiled.name, "registers_per_thread": compiled.n_regs}
    for position in requested:
        index = positions.index(position)
        dcurrent, devent, decay = tm[0, :, index].unbind(0)
        mcurrent, mevent, memory = tm[1, :, index].unbind(0)
        rcurrent, revent, residual = tv[0, :, index].unbind(0)
        ucurrent, uevent, innovation = tv[1, :, index].unbind(0)
        if core.event_observer is not None or core.current_observer is not None:
            for role, current, event, decoded, scale in (
                ("decay", dcurrent, devent, decay, core.memory_scale),
                ("residual", rcurrent, revent, residual, core.residual_scale),
                ("innovation", ucurrent, uevent, innovation, core.innovation_scale),
                ("memory", mcurrent, mevent, memory, core.memory_scale),
            ):
                if role in core.encoded_roles and core.event_observer is not None:
                    core.event_observer(role, position, current, scale, event, decoded)
                if role not in core.encoded_roles and core.current_observer is not None:
                    core.current_observer(role, position, current, decoded)
        if core.product_observer is not None:
            if core.write_innovation_scale is not None:
                innovation = (
                    core.write_innovation_count[position] * core.write_innovation_scale
                )
                uevent = (
                    innovation
                    - previous_write_code[position] * core.write_innovation_scale
                )
            previous = (
                core.decoded("memory", position - 1)
                if position
                else torch.zeros_like(memory)
            )
            previous_event = (
                tm[1, 1, positions.index(position - 1)]
                if position
                else torch.zeros_like(memory)
            )
            for name, left, right, dleft, dright in (
                (
                    "decay",
                    previous,
                    alpha[:, position, ..., None],
                    previous_event,
                    da[:, position, ..., None],
                ),
                (
                    "read",
                    key[:, position, :, None, :],
                    decay,
                    dk[:, position, :, None, :],
                    devent,
                ),
                ("innovation", residual, beta[:, position], revent, db[:, position]),
                (
                    "write",
                    write_key[:, position, :, :, None],
                    innovation[..., None, :],
                    write_dk[:, position, :, :, None],
                    uevent[..., None, :],
                ),
                (
                    "output",
                    query[:, position, :, None, :],
                    memory,
                    dq[:, position, :, None, :],
                    mevent,
                ),
            ):
                core.product_observer(name, position, left, right, dleft, dright)
    return core.output_current.permute(1, 0, 2, 3).clone()
