/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1806
 * Dataset record id: teacher::codenet_40f0f1d47b985dc2_simple_seed::grounded_direct_v1
 * sample_id: codenet_40f0f1d47b985dc2_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int combi_from_pair(const int *nr){
    int n = nr[0];
    int r = nr[1];
    int val = 1;
    for(int i = 1; i <= r; i++){
        val = (val * (n - r + i)) / i;
    }
    return val;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int combi_from_pair(const int *nr)
{
    int n = nr[0];
    int r = nr[1];

    if (r <= 0) return 1;

    if (n < 0) {
        int val = 1;
        for (int i = 1; i <= r; i++) {
            val = (val * (n - r + i)) / i;
        }
        return val;
    }

    if (r > n) return 0;

    int r_eff = r;
    int n_minus_r = n - r_eff;
    if (r_eff > n_minus_r) r_eff = n_minus_r;
    if (r_eff <= 0) return 1;

    int32_t c[(size_t)r_eff + 1];
    c[0] = 1;
    for (int j = 1; j <= r_eff; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(r_eff + 1 - j));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(c + j, vz, vl);
        j += (int)vl;
    }

    for (int i = 1; i <= n; i++) {
        int jmax = (i < r_eff) ? i : r_eff;
        int j = jmax;
        while (j > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)j);
            int idx = j - (int)vl + 1;

            vint32m1_t vcur = __riscv_vle32_v_i32m1(c + idx, vl);
            vint32m1_t vprev = __riscv_vle32_v_i32m1(c + idx - 1, vl);
            vint32m1_t vnew = __riscv_vadd_vv_i32m1(vcur, vprev, vl);
            __riscv_vse32_v_i32m1(c + idx, vnew, vl);

            j = idx - 1;
        }
    }

    return (int)c[r_eff];
}
