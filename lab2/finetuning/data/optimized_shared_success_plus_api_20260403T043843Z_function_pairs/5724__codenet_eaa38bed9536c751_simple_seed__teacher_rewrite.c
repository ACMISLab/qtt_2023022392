/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5724
 * Dataset record id: teacher::codenet_eaa38bed9536c751_simple_seed::grounded_direct_v1
 * sample_id: codenet_eaa38bed9536c751_simple_seed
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
int bfs(int st_y, int st_x, int en_y, int en_x, int w, unsigned char *tf){
    int st = st_y * w + st_x;
    int en = en_y * w + en_x;
    int end = st > en ? st : en;
    for (int i = 0; i <= end; ++i) {
        tf[i] = 0;
    }
    tf[st] = 1;
    return st == en ? 0 : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int st_y, int st_x, int en_y, int en_x, int w, unsigned char *tf)
{
    int st = st_y * w + st_x;
    int en = en_y * w + en_x;
    int end = st > en ? st : en;

    if (end >= 0) {
        size_t i = 0;
        size_t limit = (size_t)end + 1u;
        uint8_t *p = (uint8_t *)(void *)tf;
        while (i < limit) {
            size_t vl = __riscv_vsetvl_e8m8(limit - i);
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
            __riscv_vse8_v_u8m8(p + i, vz, vl);
            i += vl;
        }
    }

    tf[st] = 1;
    return st == en ? 0 : -1;
}
