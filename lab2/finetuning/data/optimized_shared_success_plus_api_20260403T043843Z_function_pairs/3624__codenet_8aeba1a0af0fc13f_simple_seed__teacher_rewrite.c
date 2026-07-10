/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3624
 * Dataset record id: teacher::codenet_8aeba1a0af0fc13f_simple_seed::grounded_direct_v1
 * sample_id: codenet_8aeba1a0af0fc13f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void init_visit_and_push(int H, int W, unsigned char *visit, int from, int *queue, int *tail) {
    int i;
    int cur = from;
    int total = H * W;

    for (i = 0; i < total; ++i) {
        visit[i] = 0;
    }

    queue[*tail] = cur;
    *tail = *tail + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_visit_and_push(int H, int W, unsigned char *visit, int from, int *queue, int *tail)
{
    int cur = from;
    int total = H * W;

    if (total > 0) {
        unsigned char *p = visit;
        size_t remaining = (size_t)total;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m8(remaining);
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)0, vl);
            __riscv_vse8_v_u8m8((uint8_t *)p, vz, vl);
            p += vl;
            remaining -= vl;
        }
    }

    queue[*tail] = cur;
    *tail = *tail + 1;
}
