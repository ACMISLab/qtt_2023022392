/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1107
 * Dataset record id: teacher::codenet_2747f29c3a80a05d_variant_a::grounded_direct_v1
 * sample_id: codenet_2747f29c3a80a05d_variant_a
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
int reduce_strided_quads(const int *src, int len, int stride, int target, int *bucket, int bucket_len) {
    int hits = 0;
    if (src == 0 || bucket == 0 || len <= 0 || stride <= 0 || bucket_len <= 0) {
        return 0;
    }

    for (int i = 0; i < bucket_len; ++i) {
        bucket[i] = 0;
    }

    for (int i = 0; i + 3 * stride < len; ++i) {
        const int *p = src + i;
        int a = p[0];
        int b = p[stride];
        int c = p[2 * stride];
        int d = p[3 * stride];
        int sum = a + b + c + d;
        int idx = i % bucket_len;

        if (sum == target && (a != b || b != c || c != d)) {
            ++hits;
            bucket[idx] += 1;
        } else if (sum > target) {
            bucket[idx] += (sum - target);
        } else {
            bucket[idx] -= (target - sum);
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_quads(const int *src, int len, int stride, int target, int *bucket, int bucket_len)
{
    if (src == 0 || bucket == 0 || len <= 0 || stride <= 0 || bucket_len <= 0) {
        return 0;
    }

    {
        int i = 0;
        while (i < bucket_len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(bucket_len - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(bucket + i, vz, vl);
            i += (int)vl;
        }
    }

    {
        int count = len - 3 * stride;
        if (count > 0) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)bucket_len);
            vint32m1_t vhits = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int base = 0; base < count; base += bucket_len) {
                int block = bucket_len;
                if (block > count - base) {
                    block = count - base;
                }

                int j = 0;
                while (j < block) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block - j));

                    const int32_t *p0 = (const int32_t *)(src + base + j);
                    const int32_t *p1 = p0 + stride;
                    const int32_t *p2 = p0 + 2 * stride;
                    const int32_t *p3 = p0 + 3 * stride;

                    vint32m1_t va = __riscv_vle32_v_i32m1(p0, vl);
                    vint32m1_t vb = __riscv_vle32_v_i32m1(p1, vl);
                    vint32m1_t vc = __riscv_vle32_v_i32m1(p2, vl);
                    vint32m1_t vd = __riscv_vle32_v_i32m1(p3, vl);

                    vint32m1_t vs0 = __riscv_vadd_vv_i32m1(va, vb, vl);
                    vint32m1_t vs1 = __riscv_vadd_vv_i32m1(vc, vd, vl);
                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vs0, vs1, vl);

                    vint32m1_t vdelta = __riscv_vsub_vx_i32m1(vsum, target, vl);

                    vbool32_t m_sum = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                    vbool32_t m_ab = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    vbool32_t m_bc = __riscv_vmseq_vv_i32m1_b32(vb, vc, vl);
                    vbool32_t m_cd = __riscv_vmseq_vv_i32m1_b32(vc, vd, vl);
                    vbool32_t m_all = __riscv_vmand_mm_b32(m_ab, m_bc, vl);
                    m_all = __riscv_vmand_mm_b32(m_all, m_cd, vl);

                    vbool32_t m_hit = __riscv_vmand_mm_b32(m_sum, __riscv_vmnot_m_b32(m_all, vl), vl);

                    vdelta = __riscv_vadd_vx_i32m1_m(m_hit, vdelta, 1, vl);
                    vhits = __riscv_vadd_vx_i32m1_m(m_hit, vhits, 1, vl);

                    int32_t *bp = (int32_t *)bucket + j;
                    vint32m1_t vbuck = __riscv_vle32_v_i32m1(bp, vl);
                    vbuck = __riscv_vadd_vv_i32m1(vbuck, vdelta, vl);
                    __riscv_vse32_v_i32m1(bp, vbuck, vl);

                    j += (int)vl;
                }
            }

            (void)__riscv_vsetvl_e32m1(vlmax);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vhits, vzero, vlmax);
            return __riscv_vmv_x_s_i32m1_i32(red);
        }
    }

    return 0;
}
