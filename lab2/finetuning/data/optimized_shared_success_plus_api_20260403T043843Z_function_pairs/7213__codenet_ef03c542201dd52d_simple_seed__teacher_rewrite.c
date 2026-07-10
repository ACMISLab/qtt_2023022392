/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7213
 * Dataset record id: teacher::codenet_ef03c542201dd52d_simple_seed::skeleton_first_v1
 * sample_id: codenet_ef03c542201dd52d_simple_seed
 * split: val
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
void prime_seed_fp(const double *restrict a, const double *restrict n, long long count, long long *restrict out) {
    extern double pow(double, double);

    for (long long idx = 0; idx < count; ++idx) {
        double a_val = a[idx];
        double n_val = n[idx];

        long long tmp = (long long)a_val;
        long long tmp1 = (long long)n_val;

        long long start = (long long)pow(a_val, (1.0 / n_val)) + 1;
        if (start < 1) start = 1;

        long long best = 0;
        int found = 0;

        for (long long i = start; i > 0; --i) {
            long long p = (long long)pow((double)i, (double)tmp1);
            int ok = (p != 0) && ((tmp % p) == 0);
            best = (!found && ok) ? i : best;
            found |= ok;
        }

        out[idx] = best;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_seed_fp(const double *restrict a, const double *restrict n, long long count, long long *restrict out)
{
    extern double pow(double, double);

    for (long long idx = 0; idx < count; ++idx) {
        double a_val = a[idx];
        double n_val = n[idx];

        long long tmp = (long long)a_val;
        long long tmp1 = (long long)n_val;

        long long start = (long long)pow(a_val, (1.0 / n_val)) + 1;
        if (start < 1) {
            start = 1;
        }

        long long best = 0;

        if (tmp1 <= 0) {
            for (long long i = start; i > 0; --i) {
                long long p = (long long)pow((double)i, (double)tmp1);
                if (p != 0 && (tmp % p) == 0) {
                    best = i;
                    break;
                }
            }
            out[idx] = best;
            continue;
        }

        long long i0 = start;
        while (i0 > 0) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)i0);

            vuint64m1_t vseq = __riscv_vid_v_u64m1(vl);
            vint64m1_t vseq_i = __riscv_vreinterpret_v_u64m1_i64m1(vseq);
            vint64m1_t vi = __riscv_vrsub_vx_i64m1(vseq_i, i0, vl);

            vint64m1_t vp = __riscv_vmv_v_x_i64m1(1, vl);
            vint64m1_t vbase = vi;

            long long e = tmp1;
            while (e) {
                if (e & 1) {
                    vp = __riscv_vmul_vv_i64m1(vp, vbase, vl);
                }
                e >>= 1;
                if (e) {
                    vbase = __riscv_vmul_vv_i64m1(vbase, vbase, vl);
                }
            }

            vint64m1_t vtmp = __riscv_vmv_v_x_i64m1(tmp, vl);
            vbool64_t nz = __riscv_vmsne_vx_i64m1_b64(vp, 0, vl);
            vint64m1_t vrem = __riscv_vrem_vv_i64m1_m(nz, vtmp, vp, vl);
            vbool64_t rem0 = __riscv_vmseq_vx_i64m1_b64(vrem, 0, vl);
            vbool64_t ok = __riscv_vmand_mm_b64(nz, rem0, vl);

            long pos = __riscv_vfirst_m_b64(ok, vl);
            if (pos >= 0) {
                best = i0 - (long long)pos;
                break;
            }

            i0 -= (long long)vl;
        }

        out[idx] = best;
    }
}
