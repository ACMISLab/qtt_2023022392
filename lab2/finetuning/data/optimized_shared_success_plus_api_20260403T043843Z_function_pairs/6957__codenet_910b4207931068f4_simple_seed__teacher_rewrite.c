/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6957
 * Dataset record id: teacher::codenet_910b4207931068f4_simple_seed::grounded_direct_v1
 * sample_id: codenet_910b4207931068f4_simple_seed
 * split: val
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
void clear_marks_and_reset_queue(char *row, int m, int *queue_size) {
    int j = 1;
    while (j <= m) {
        if (row[j] == '*') {
            row[j] = '.';
        }
        j++;
    }
    while (*queue_size > 0) {
        (*queue_size)--;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear_marks_and_reset_queue(char *row, int m, int *queue_size)
{
    if (m >= 1) {
        uint8_t *p = (uint8_t *)row + 1;
        size_t n = (size_t)m;

        const size_t vlmax = __riscv_vsetvlmax_e8m1();
        const vuint64m8_t vid = __riscv_vid_v_u64m8(vlmax);

        for (size_t off = 0; off < n; off += vlmax) {
            const size_t rem = n - off;
            const vbool8_t active = __riscv_vmsltu_vx_u64m8_b8(vid, (uint64_t)rem, vlmax);

            const vuint8m1_t v = __riscv_vle8_v_u8m1_m(active, p + off, vlmax);
            vbool8_t is_star = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'*', vlmax);
            is_star = __riscv_vmand_mm_b8(is_star, active, vlmax);

            const vuint8m1_t out = __riscv_vmerge_vxm_u8m1(v, (uint8_t)'.', is_star, vlmax);
            __riscv_vse8_v_u8m1_m(active, p + off, out, vlmax);
        }
    }

    if (*queue_size > 0) {
        *queue_size = 0;
    }
}
