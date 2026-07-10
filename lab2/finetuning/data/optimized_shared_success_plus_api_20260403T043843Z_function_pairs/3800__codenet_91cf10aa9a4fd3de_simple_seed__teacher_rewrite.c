/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3800
 * Dataset record id: teacher::codenet_91cf10aa9a4fd3de_simple_seed::grounded_direct_v1
 * sample_id: codenet_91cf10aa9a4fd3de_simple_seed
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
int clear_run5(int *restrict row, int j, int cnt) {
    int f = 0;
    if (cnt >= 3) {
        int n = row[j];
        int active = 1;
        for (int k = j; k < 5; ++k) {
            int same = active && (row[k] == n);
            row[k] = same ? 0 : row[k];
            active = same;
        }
        f = 1;
    }
    return f;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_run5(int *restrict row, int j, int cnt)
{
    if (cnt < 3) {
        return 0;
    }

    int n = row[j];
    int seg = 5 - j;

    size_t vl = __riscv_vsetvl_e32m1((size_t)seg);
    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);
    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, n, vl);

    vbool32_t mneq = __riscv_vmnot_m_b32(meq, vl);
    long first_neq = __riscv_vfirst_m_b32(mneq, vl);
    unsigned clear_len = (first_neq < 0) ? (unsigned)seg : (unsigned)first_neq;

    vuint32m1_t idx = __riscv_vid_v_u32m1(vl);
    vbool32_t mclear = __riscv_vmsltu_vx_u32m1_b32(idx, clear_len, vl);
    vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
    __riscv_vse32_v_i32m1_m(mclear, (int32_t *)(row + j), zeros, vl);

    return 1;
}
