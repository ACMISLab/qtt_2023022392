/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1501
 * Dataset record id: teacher::codenet_35c0e83e58bffcf2_variant_a::grounded_direct_v1
 * sample_id: codenet_35c0e83e58bffcf2_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int selective_stride_compact(int *a, int n, int stride, int gate) {
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (gate < 0) {
        if (gate == (-2147483647 - 1)) {
            gate = 2147483647;
        } else {
            gate = -gate;
        }
    }
    if (gate == 0) {
        gate = 1;
    }

    int read = 0;
    int write = 0;
    long long score = 0;

    while (read < n) {
        int cur = *(a + read);
        int next = (read + stride < n) ? *(a + read + stride) : cur;
        int diff = next - cur;

        if (diff > gate) {
            *(a + write) = diff;
            score += diff;
            write++;
        } else if (diff < -gate) {
            *(a + write) = -diff;
            score += -diff;
            write++;
        } else if ((read % stride) == 0) {
            score += cur;
        }

        read++;
    }

    int k = write;
    while (k < n) {
        *(a + k) = 0;
        k++;
    }

    int idx = 0;
    while (idx < write) {
        if ((long long)*(a + idx) > (long long)gate * 2LL) {
            *(a + idx) -= gate;
        } else if (*(a + idx) < gate) {
            *(a + idx) += 1;
        }
        idx += stride;
    }

    long long result = score + write;
    if (result > 2147483647LL) {
        result = 2147483647LL;
    } else if (result < (-2147483647LL - 1LL)) {
        result = -2147483647LL - 1LL;
    }
    return (int)result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int selective_stride_compact(int *a, int n, int stride, int gate)
{
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (gate < 0) {
        if (gate == (-2147483647 - 1)) {
            gate = 2147483647;
        } else {
            gate = -gate;
        }
    }
    if (gate == 0) {
        gate = 1;
    }

    int read = 0;
    int write = 0;
    long long score = 0;

    while (read < n) {
        int cur = a[read];
        int next = (read + stride < n) ? a[read + stride] : cur;
        int diff = next - cur;

        if (diff > gate) {
            a[write] = diff;
            score += (long long)diff;
            write++;
        } else if (diff < -gate) {
            int ad = -diff;
            a[write] = ad;
            score += (long long)ad;
            write++;
        } else if ((read % stride) == 0) {
            score += (long long)cur;
        }
        read++;
    }

    int k = write;
    while (k < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(a + k, vz, vl);
        k += (int)vl;
    }

    if (write > 0) {
        int count = (write + stride - 1) / stride;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        int gate2 = (gate > 1073741823) ? 2147483647 : (gate * 2);

        int pos = 0;
        while (pos < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - pos));
            int32_t *base = (int32_t *)(a + pos * stride);
            vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);
            vbool32_t m_sub = __riscv_vmsgt_vx_i32m1_b32(vs, gate2, vl);
            vbool32_t m_add = __riscv_vmslt_vx_i32m1_b32(vs, gate, vl);

            vint32m1_t vout = vs;
            vout = __riscv_vsub_vx_i32m1_mu(m_sub, vout, vout, gate, vl);
            vout = __riscv_vadd_vx_i32m1_mu(m_add, vout, vout, 1, vl);

            __riscv_vsse32_v_i32m1(base, byte_stride, vout, vl);
            pos += (int)vl;
        }
    }

    long long result = score + (long long)write;
    if (result > 2147483647LL) {
        result = 2147483647LL;
    } else if (result < (-2147483647LL - 1LL)) {
        result = -2147483647LL - 1LL;
    }
    return (int)result;
}
