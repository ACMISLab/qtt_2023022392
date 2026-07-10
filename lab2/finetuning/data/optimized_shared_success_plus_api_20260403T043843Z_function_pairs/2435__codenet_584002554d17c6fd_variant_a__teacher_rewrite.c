/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2435
 * Dataset record id: teacher::codenet_584002554d17c6fd_variant_a::grounded_direct_v1
 * sample_id: codenet_584002554d17c6fd_variant_a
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
int gather_stride_primes(const int *input, int length, int stride, int *prime_out, int *prefix_count_out, int capacity)
{
    int out = 0;
    int i;

    if (!input || !prime_out || !prefix_count_out || length <= 0 || stride <= 0 || capacity <= 0) {
        return 0;
    }

    for (i = 0; i < length; i += stride) {
        int v = *(input + i);
        int prime = 1;
        int d;

        if (v < 2) {
            prime = 0;
        } else if (v == 2 || v == 3 || v == 5) {
            prime = 1;
        } else if (v % 2 == 0 || v % 3 == 0 || v % 5 == 0) {
            prime = 0;
        } else {
            for (d = 7; d <= v / d; d += 2) {
                if (v % d == 0) {
                    prime = 0;
                    break;
                }
            }
        }

        if (prime) {
            if (out >= capacity) {
                break;
            }
            prime_out[out] = v;
            prefix_count_out[out] = out + 1;
            out++;
        }
    }

    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gather_stride_primes(const int *input, int length, int stride, int *prime_out,
                        int *prefix_count_out, int capacity)
{
    int out = 0;

    if (!input || !prime_out || !prefix_count_out || length <= 0 || stride <= 0 || capacity <= 0) {
        return 0;
    }

    int count = (length + stride - 1) / stride;
    long byte_stride = (long)stride * (long)sizeof(int);

    int idx = 0;
    while (idx < count && out < capacity) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        const int32_t *base = (const int32_t *)(input + (long)idx * (long)stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m2 = __riscv_vmseq_vx_i32m1_b32(v, 2, vl);
        vbool32_t m3 = __riscv_vmseq_vx_i32m1_b32(v, 3, vl);
        vbool32_t m5 = __riscv_vmseq_vx_i32m1_b32(v, 5, vl);
        vbool32_t prime_mask = __riscv_vmor_mm_b32(m2, __riscv_vmor_mm_b32(m3, m5, vl), vl);

        vbool32_t mgt5 = __riscv_vmsgt_vx_i32m1_b32(v, 5, vl);

        vint32m1_t v_and1 = __riscv_vand_vx_i32m1(v, 1, vl);
        vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(v_and1, 0, vl);

        vint32m1_t rem3 = __riscv_vrem_vx_i32m1(v, 3, vl);
        vbool32_t mdiv3 = __riscv_vmseq_vx_i32m1_b32(rem3, 0, vl);

        vint32m1_t rem5 = __riscv_vrem_vx_i32m1(v, 5, vl);
        vbool32_t mdiv5 = __riscv_vmseq_vx_i32m1_b32(rem5, 0, vl);

        vbool32_t active = __riscv_vmand_mm_b32(mgt5, modd, vl);
        active = __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(mdiv3, vl), vl);
        active = __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(mdiv5, vl), vl);

        for (int d = 7; d <= 46340; d += 2) {
            vint32m1_t q = __riscv_vdiv_vx_i32m1(v, d, vl);
            vbool32_t mlim = __riscv_vmsge_vx_i32m1_b32(q, d, vl);
            vbool32_t mtest = __riscv_vmand_mm_b32(active, mlim, vl);
            if (__riscv_vcpop_m_b32(mtest, vl) == 0) {
                break;
            }

            vint32m1_t rem = __riscv_vrem_vx_i32m1(v, d, vl);
            vbool32_t mdiv = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
            vbool32_t mcomp = __riscv_vmand_mm_b32(mtest, mdiv, vl);
            active = __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(mcomp, vl), vl);
        }

        prime_mask = __riscv_vmor_mm_b32(prime_mask, active, vl);

        size_t prime_cnt = __riscv_vcpop_m_b32(prime_mask, vl);
        if (prime_cnt) {
            int remain = capacity - out;
            size_t store_cnt = prime_cnt < (size_t)remain ? prime_cnt : (size_t)remain;

            vint32m1_t compressed = __riscv_vcompress_vm_i32m1(v, prime_mask, vl);
            size_t vl_store = __riscv_vsetvl_e32m1(store_cnt);

            __riscv_vse32_v_i32m1((int32_t *)(prime_out + out), compressed, vl_store);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl_store);
            vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)(out + 1), vl_store);
            __riscv_vse32_v_u32m1((uint32_t *)(prefix_count_out + out), vid, vl_store);

            out += (int)store_cnt;
            if (store_cnt != prime_cnt) {
                break;
            }
        }

        idx += (int)vl;
    }

    return out;
}
