/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5416
 * Dataset record id: teacher::codenet_d78632b84d8686e9_simple_seed::grounded_direct_v1
 * sample_id: codenet_d78632b84d8686e9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int find_target_value(const char *board, const int *dis, int h, int w, int n, int *pos) {
    int idx = 0;
    int total = h * w;
    char target = (char)('0' + n);
    while (idx < total) {
        if (board[idx] == target) {
            pos[0] = idx / w;
            pos[1] = idx % w;
            return dis[idx];
        }
        ++idx;
    }
    pos[0] = -1;
    pos[1] = -1;
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_target_value(const char *board, const int *dis, int h, int w, int n, int *pos)
{
    const int total = h * w;
    const char target_char = (char)('0' + n);
    const unsigned char target = (unsigned char)target_char;

    for (int idx = 0; idx < total;) {
        const size_t vl = __riscv_vsetvl_e8m1((size_t)(total - idx));
        const vuint8m1_t vboard =
            __riscv_vle8_v_u8m1((const uint8_t *)(const void *)(board + idx), vl);
        const vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vboard, target, vl);
        const long first = __riscv_vfirst_m_b8(m, vl);
        if (first >= 0) {
            const int found = idx + (int)first;
            pos[0] = found / w;
            pos[1] = found % w;
            return dis[found];
        }
        idx += (int)vl;
    }

    pos[0] = -1;
    pos[1] = -1;
    return -1;
}
