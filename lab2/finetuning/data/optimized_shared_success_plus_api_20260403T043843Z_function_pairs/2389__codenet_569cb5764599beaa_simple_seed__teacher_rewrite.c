/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2389
 * Dataset record id: teacher::codenet_569cb5764599beaa_simple_seed::grounded_direct_v1
 * sample_id: codenet_569cb5764599beaa_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void relax_polc_dp(int *restrict p, int n, const int *restrict polc, int polc_count) {
    for (int k = 0; k < polc_count; ++k) {
        int plc = polc[k];
        for (int i = plc; i < n; ++i) {
            int cand = p[i - plc] + 1;
            p[i] = (p[i] < cand) ? p[i] : cand;
        }
        if ((plc & 1) != 0) {
            for (int i = plc; i < n; ++i) {
                int cand = p[i - plc] + 1;
                p[i] = (p[i] < cand) ? p[i] : cand;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_polc_dp(int *restrict p, int n, const int *restrict polc,
                   int polc_count)
{
    for (int k = 0; k < polc_count; ++k) {
        int plc = polc[k];
        if (plc <= 0) {
            continue;
        }

        int repeats = ((plc & 1) != 0) ? 2 : 1;
        for (int rep = 0; rep < repeats; ++rep) {
            for (int i = plc; i < n;) {
                size_t remain = (size_t)(n - i);
                size_t chunk = remain;
                if (chunk > (size_t)plc) {
                    chunk = (size_t)plc;
                }

                size_t vl = __riscv_vsetvl_e32m1(chunk);

                vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(p + (i - plc)), vl);
                vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(p + i), vl);

                vint32m1_t vout = __riscv_vmin_vv_i32m1(vcur, vcand, vl);
                __riscv_vse32_v_i32m1((int32_t *)(p + i), vout, vl);

                i += (int)vl;
            }
        }
    }
}
