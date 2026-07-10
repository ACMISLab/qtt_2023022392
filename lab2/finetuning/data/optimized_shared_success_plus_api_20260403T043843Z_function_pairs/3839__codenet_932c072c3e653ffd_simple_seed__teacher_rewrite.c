/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3839
 * Dataset record id: teacher::codenet_932c072c3e653ffd_simple_seed::grounded_direct_v1
 * sample_id: codenet_932c072c3e653ffd_simple_seed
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
int Check(const int *restrict jwelx, const int *restrict jwely, int x, int y, int n) {
    int idx = -1;
    for (int i = 0; i < n; ++i) {
        int match = (jwelx[i] == x && jwely[i] == y);
        idx = (idx == -1 && match) ? i : idx;
    }
    return idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int Check(const int *restrict jwelx, const int *restrict jwely, int x, int y, int n)
{
    if (n <= 0) return -1;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(jwelx + i), vl);
        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(jwely + i), vl);

        vbool32_t mx = __riscv_vmseq_vx_i32m1_b32(vx, x, vl);
        vbool32_t my = __riscv_vmseq_vx_i32m1_b32(vy, y, vl);
        vbool32_t m = __riscv_vmand_mm_b32(mx, my, vl);
        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) {
            return i + (int)first;
        }

        i += (int)vl;
    }

    return -1;
}
