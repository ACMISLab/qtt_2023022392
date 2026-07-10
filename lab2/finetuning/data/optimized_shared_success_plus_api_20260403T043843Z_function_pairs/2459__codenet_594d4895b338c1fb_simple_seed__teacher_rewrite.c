/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2459
 * Dataset record id: teacher::codenet_594d4895b338c1fb_simple_seed::grounded_direct_v1
 * sample_id: codenet_594d4895b338c1fb_simple_seed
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
int has_horizontal_run_ge3_at(const int *restrict board, int W, int x, int y) {
    int v = board[y * W + x];
    int valid = (v != -1);
    int cnt = 1;

    for (int xx = x + 1; valid && xx < W && board[y * W + xx] == v; ++xx) {
        ++cnt;
    }

    return (valid && cnt >= 3) ? 1 : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int has_horizontal_run_ge3_at(const int *restrict board, int W, int x, int y)
{
    int base = y * W;
    int v = board[base + x];
    if (v == -1) return 0;

    if (x + 2 >= W) return 0;

    const int32_t *ptr = (const int32_t *)(board + base + x + 1);
    size_t vl = __riscv_vsetvl_e32m1(2);
    vint32m1_t vv = __riscv_vle32_v_i32m1(ptr, vl);
    vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(vv, (int32_t)v, vl);

    return (__riscv_vcpop_m_b32(eq, vl) == vl) ? 1 : 0;
}
