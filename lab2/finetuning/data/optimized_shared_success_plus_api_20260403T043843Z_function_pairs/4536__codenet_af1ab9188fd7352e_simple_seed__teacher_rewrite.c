/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4536
 * Dataset record id: teacher::codenet_af1ab9188fd7352e_simple_seed::grounded_direct_v1
 * sample_id: codenet_af1ab9188fd7352e_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
double rvv_seed_counter_neg_fp_v1(const long long *restrict V, int N, long long A,
                                  float *restrict counter, long long min_key, int range)
{
    for (int i = 0; i < range; ++i) {
        counter[i] = 0.0f;
    }

    for (int i = 0; i < N; ++i) {
        long long key = -V[i];
        long long idx_ll = key - min_key;
        unsigned long long u = (unsigned long long)idx_ll;
        if (u < (unsigned long long)range) {
            counter[(int)u] += 1.0f;
        }
    }

    double took_number = (double)A;
    return took_number;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_counter_neg_fp_v1(const long long *restrict V, int N, long long A, float *restrict counter, long long min_key, int range)
{
    for (int i = 0; i < range; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(range - i));
        vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        __riscv_vse32_v_f32m1(counter + i, vz, vl);
        i += (int)vl;
    }

    const unsigned long long urange = (unsigned long long)range;
    int i = 0;
    for (; i + 1 < N; i += 2) {
        size_t vl = __riscv_vsetvl_e64m1(2);

        vint64m1_t vv = __riscv_vle64_v_i64m1((const int64_t *)(V + i), vl);
        vint64m1_t key = __riscv_vneg_v_i64m1(vv, vl);
        vint64m1_t idx = __riscv_vsub_vx_i64m1(key, min_key, vl);
        vuint64m1_t idxu = __riscv_vreinterpret_v_i64m1_u64m1(idx);

        vbool64_t m_valid = __riscv_vmsltu_vx_u64m1_b64(idxu, urange, vl);
        size_t valid_count = __riscv_vcpop_m_b64(m_valid, vl);
        if (valid_count == 0) {
            continue;
        }
        if (valid_count == 1) {
            long first = __riscv_vfirst_m_b64(m_valid, vl);
            vuint64m1_t shifted = __riscv_vslidedown_vx_u64m1(idxu, (size_t)first, vl);
            unsigned long long u = __riscv_vmv_x_s_u64m1_u64(shifted);
            counter[(int)u] += 1.0f;
            continue;
        }

        unsigned long long u0 = __riscv_vmv_x_s_u64m1_u64(idxu);
        vuint64m1_t idx1v = __riscv_vslidedown_vx_u64m1(idxu, 1, vl);
        unsigned long long u1 = __riscv_vmv_x_s_u64m1_u64(idx1v);
        if (u0 == u1) {
            counter[(int)u0] += 1.0f;
            counter[(int)u0] += 1.0f;
            continue;
        }

        uint32_t offbuf[2];
        offbuf[0] = (uint32_t)u0 << 2;
        offbuf[1] = (uint32_t)u1 << 2;
        vuint32m1_t off = __riscv_vle32_v_u32m1(offbuf, vl);
        vfloat32m1_t cur = __riscv_vloxei32_v_f32m1(counter, off, vl);
        vfloat32m1_t next = __riscv_vfadd_vf_f32m1(cur, 1.0f, vl);
        __riscv_vsoxei32_v_f32m1(counter, off, next, vl);
    }

    for (; i < N; ++i) {
        long long key = -V[i];
        long long idx_ll = key - min_key;
        unsigned long long u = (unsigned long long)idx_ll;
        if (u < urange) {
            counter[(int)u] += 1.0f;
        }
    }

    double took_number = (double)A;
    return took_number;
}
