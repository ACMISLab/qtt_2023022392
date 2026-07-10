/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3360
 * Dataset record id: teacher::codenet_7ff97dcfd381f378_variant_a::grounded_direct_v1
 * sample_id: codenet_7ff97dcfd381f378_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int sieve_stride_reduce(const int *src, int n, int stride, int *selected, unsigned char *is_prime, long long *sum_out) {
    if (src == 0 || selected == 0 || is_prime == 0 || sum_out == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (n > 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; (long long)p * p < n; ++p) {
        if (is_prime[p]) {
            for (int j = p * p; j < n; j += p) {
                is_prime[j] = 0;
            }
        }
    }

    long long sum = 0;
    int out_count = 0;
    for (int i = 0; i < n; ++i) {
        int v = *(src + i * stride);
        if (is_prime[i]) {
            selected[out_count++] = v;
            sum += (long long)v * (i + 1);
        } else if ((i % 3) == 0 && v > 0) {
            sum += v / 2;
        }
    }

    *sum_out = sum;
    return out_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_stride_reduce(const int *src, int n, int stride, int *selected, unsigned char *is_prime, long long *sum_out)
{
    if (src == 0 || selected == 0 || is_prime == 0 || sum_out == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (n > 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; (long long)p * (long long)p < (long long)n; ++p) {
        if (is_prime[p]) {
            for (int j = p * p; j < n; j += p) {
                is_prime[j] = 0;
            }
        }
    }

    long long sum = 0;
    int out_count = 0;
    long byte_stride = (long)stride * (long)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vuint8mf4_t p8 = __riscv_vle8_v_u8mf4((const uint8_t *)(is_prime + i), vl);
        vuint16mf2_t p16 = __riscv_vwaddu_vx_u16mf2(p8, 0, vl);
        vuint32m1_t p32 = __riscv_vwaddu_vx_u32m1(p16, 0, vl);
        vbool32_t mprime = __riscv_vmsne_vx_u32m1_b32(p32, 0, vl);

        size_t nprime = __riscv_vcpop_m_b32(mprime, vl);
        if (nprime) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(vsrc, mprime, vl);
            __riscv_vse32_v_i32m1((int32_t *)(selected + out_count), packed, nprime);
            out_count += (int)nprime;
        }

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx0 = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t idx1 = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vl);

        vuint32m1_t rem3 = __riscv_vremu_vx_u32m1(idx0, 3, vl);
        vbool32_t mm3 = __riscv_vmseq_vx_u32m1_b32(rem3, 0, vl);
        vbool32_t mvpos = __riscv_vmsgt_vx_i32m1_b32(vsrc, 0, vl);
        vbool32_t mnotprime = __riscv_vmnot_m_b32(mprime, vl);
        vbool32_t melse = __riscv_vmand_mm_b32(__riscv_vmand_mm_b32(mnotprime, mm3, vl), mvpos, vl);

        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(vsrc, 0, vl);
        vuint64m2_t idx64u = __riscv_vwaddu_vx_u64m2(idx1, 0, vl);
        vint64m2_t idx64 = __riscv_vreinterpret_v_u64m2_i64m2(idx64u);
        vint64m2_t tprime = __riscv_vmul_vv_i64m2(v64, idx64, vl);

        vint32m1_t half32 = __riscv_vsra_vx_i32m1(vsrc, 1, vl);
        vint64m2_t telse = __riscv_vwadd_vx_i64m2(half32, 0, vl);

        vint64m2_t term = __riscv_vmv_v_x_i64m2(0, vl);
        term = __riscv_vmerge_vvm_i64m2(term, tprime, mprime, vl);
        term = __riscv_vmerge_vvm_i64m2(term, telse, melse, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, term, vl);

        i += (int)vl;
    }

    vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
    sum = (long long)__riscv_vmv_x_s_i64m1_i64(red);

    *sum_out = sum;
    return out_count;
}
