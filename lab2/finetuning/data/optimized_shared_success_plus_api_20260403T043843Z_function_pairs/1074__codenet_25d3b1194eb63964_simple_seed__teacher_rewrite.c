/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1074
 * Dataset record id: teacher::codenet_25d3b1194eb63964_simple_seed::grounded_direct_v1
 * sample_id: codenet_25d3b1194eb63964_simple_seed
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
void simple_seed_step(int state[2], int n, int step, int *qq_size, int *book, int book_len) {
    int i = 0;
    state[0] = state[0] + 1;
    state[1] = state[1] + step;
    if (state[0] > n) {
        return;
    }
    *qq_size = 0;
    while (i < book_len) {
        book[i] = 0;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_step(int state[2], int n, int step, int *qq_size, int *book, int book_len)
{
    state[0] = state[0] + 1;
    state[1] = state[1] + step;
    if (state[0] > n) {
        return;
    }

    *qq_size = 0;

    int i = 0;
    if (book_len > 0) {
        while (i < book_len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(book_len - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(book + i, vz, vl);
            i += (int)vl;
        }
    }
}
