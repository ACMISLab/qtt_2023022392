/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4709
 * Dataset record id: teacher::codenet_b69fe873160377ed_variant_b::grounded_direct_v1
 * sample_id: codenet_b69fe873160377ed_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int find_stencil_cycle_entry(
    int rows,
    int cols,
    const int seed[rows][cols],
    int slow_state[rows][cols],
    int fast_state[rows][cols],
    int scratch[rows][cols],
    int max_steps,
    int *entry_step)
{
    int r, c;

    if (rows <= 0 || cols <= 0 || max_steps <= 0) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            slow_state[r][c] = seed[r][c];
            fast_state[r][c] = seed[r][c];
        }
    }

    int steps = 0;
    while (steps < max_steps) {
        for (int which = 0; which < 2; ++which) {
            int hops = (which == 0) ? 1 : 2;
            int (*state)[cols] = (which == 0) ? slow_state : fast_state;

            for (int h = 0; h < hops; ++h) {
                for (r = 0; r < rows; ++r) {
                    for (c = 0; c < cols; ++c) {
                        int sum = state[r][c];
                        int cnt = 1;

                        if (r > 0) {
                            sum += state[r - 1][c];
                            ++cnt;
                        }
                        if (r + 1 < rows) {
                            sum += state[r + 1][c];
                            ++cnt;
                        }
                        if (c > 0) {
                            sum += state[r][c - 1];
                            ++cnt;
                        }
                        if (c + 1 < cols) {
                            sum += state[r][c + 1];
                            ++cnt;
                        }

                        scratch[r][c] = sum / cnt;
                    }
                }

                for (r = 0; r < rows; ++r) {
                    for (c = 0; c < cols; ++c) {
                        state[r][c] = scratch[r][c];
                    }
                }
            }
        }

        int same = 1;
        for (r = 0; r < rows && same; ++r) {
            for (c = 0; c < cols; ++c) {
                if (slow_state[r][c] != fast_state[r][c]) {
                    same = 0;
                    break;
                }
            }
        }

        if (same) {
            int mu = 0;

            for (r = 0; r < rows; ++r) {
                for (c = 0; c < cols; ++c) {
                    slow_state[r][c] = seed[r][c];
                }
            }

            while (mu < max_steps) {
                int equal_now = 1;
                for (r = 0; r < rows && equal_now; ++r) {
                    for (c = 0; c < cols; ++c) {
                        if (slow_state[r][c] != fast_state[r][c]) {
                            equal_now = 0;
                            break;
                        }
                    }
                }

                if (equal_now) {
                    if (entry_step) {
                        *entry_step = mu;
                    }
                    return 1;
                }

                for (int which = 0; which < 2; ++which) {
                    int (*state)[cols] = (which == 0) ? slow_state : fast_state;

                    for (r = 0; r < rows; ++r) {
                        for (c = 0; c < cols; ++c) {
                            int sum = state[r][c];
                            int cnt = 1;

                            if (r > 0) {
                                sum += state[r - 1][c];
                                ++cnt;
                            }
                            if (r + 1 < rows) {
                                sum += state[r + 1][c];
                                ++cnt;
                            }
                            if (c > 0) {
                                sum += state[r][c - 1];
                                ++cnt;
                            }
                            if (c + 1 < cols) {
                                sum += state[r][c + 1];
                                ++cnt;
                            }

                            scratch[r][c] = sum / cnt;
                        }
                    }

                    for (r = 0; r < rows; ++r) {
                        for (c = 0; c < cols; ++c) {
                            state[r][c] = scratch[r][c];
                        }
                    }
                }

                ++mu;
            }

            return 0;
        }

        ++steps;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_stencil_cycle_entry(
    int rows,
    int cols,
    const int seed[rows][cols],
    int slow_state[rows][cols],
    int fast_state[rows][cols],
    int scratch[rows][cols],
    int max_steps,
    int *entry_step)
{
    int r, c;

    if (rows <= 0 || cols <= 0 || max_steps <= 0) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(&seed[r][c]), vl);
            __riscv_vse32_v_i32m1((int32_t *)(&slow_state[r][c]), v, vl);
            __riscv_vse32_v_i32m1((int32_t *)(&fast_state[r][c]), v, vl);
            c += (int)vl;
        }
    }

    int steps = 0;
    while (steps < max_steps) {
        for (int which = 0; which < 2; ++which) {
            int hops = (which == 0) ? 1 : 2;
            int (*state)[cols] = (which == 0) ? slow_state : fast_state;

            for (int h = 0; h < hops; ++h) {
                for (r = 0; r < rows; ++r) {
                    int has_up = (r > 0);
                    int has_down = (r + 1 < rows);
                    int cnt_interior = 3 + has_up + has_down;

                    {
                        int sum = state[r][0];
                        int cnt = 1;
                        if (has_up) {
                            sum += state[r - 1][0];
                            ++cnt;
                        }
                        if (has_down) {
                            sum += state[r + 1][0];
                            ++cnt;
                        }
                        if (cols > 1) {
                            sum += state[r][1];
                            ++cnt;
                        }
                        scratch[r][0] = sum / cnt;
                    }

                    if (cols > 2) {
                        c = 1;
                        int end = cols - 1;
                        while (c < end) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));
                            vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(&state[r][c]), vl);
                            vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(&state[r][c - 1]), vl);
                            vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(&state[r][c + 1]), vl);

                            vs = __riscv_vadd_vv_i32m1(vs, vleft, vl);
                            vs = __riscv_vadd_vv_i32m1(vs, vright, vl);
                            if (has_up) {
                                vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(&state[r - 1][c]), vl);
                                vs = __riscv_vadd_vv_i32m1(vs, vup, vl);
                            }
                            if (has_down) {
                                vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(&state[r + 1][c]), vl);
                                vs = __riscv_vadd_vv_i32m1(vs, vdown, vl);
                            }
                            vs = __riscv_vdiv_vx_i32m1(vs, (int32_t)cnt_interior, vl);
                            __riscv_vse32_v_i32m1((int32_t *)(&scratch[r][c]), vs, vl);
                            c += (int)vl;
                        }
                    }

                    if (cols > 1) {
                        int last = cols - 1;
                        int sum = state[r][last];
                        int cnt = 1;
                        if (has_up) {
                            sum += state[r - 1][last];
                            ++cnt;
                        }
                        if (has_down) {
                            sum += state[r + 1][last];
                            ++cnt;
                        }
                        sum += state[r][last - 1];
                        ++cnt;
                        scratch[r][last] = sum / cnt;
                    }
                }

                for (r = 0; r < rows; ++r) {
                    c = 0;
                    while (c < cols) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(&scratch[r][c]), vl);
                        __riscv_vse32_v_i32m1((int32_t *)(&state[r][c]), v, vl);
                        c += (int)vl;
                    }
                }
            }
        }

        int same = 1;
        for (r = 0; r < rows && same; ++r) {
            c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(&slow_state[r][c]), vl);
                vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(&fast_state[r][c]), vl);
                vbool32_t neq = __riscv_vmsne_vv_i32m1_b32(va, vb, vl);
                if (__riscv_vcpop_m_b32(neq, vl) != 0) {
                    same = 0;
                    break;
                }
                c += (int)vl;
            }
        }

        if (same) {
            int mu = 0;

            for (r = 0; r < rows; ++r) {
                c = 0;
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(&seed[r][c]), vl);
                    __riscv_vse32_v_i32m1((int32_t *)(&slow_state[r][c]), v, vl);
                    c += (int)vl;
                }
            }

            while (mu < max_steps) {
                int equal_now = 1;
                for (r = 0; r < rows && equal_now; ++r) {
                    c = 0;
                    while (c < cols) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(&slow_state[r][c]), vl);
                        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(&fast_state[r][c]), vl);
                        vbool32_t neq = __riscv_vmsne_vv_i32m1_b32(va, vb, vl);
                        if (__riscv_vcpop_m_b32(neq, vl) != 0) {
                            equal_now = 0;
                            break;
                        }
                        c += (int)vl;
                    }
                }

                if (equal_now) {
                    if (entry_step) {
                        *entry_step = mu;
                    }
                    return 1;
                }

                for (int which = 0; which < 2; ++which) {
                    int (*state)[cols] = (which == 0) ? slow_state : fast_state;

                    for (r = 0; r < rows; ++r) {
                        int has_up = (r > 0);
                        int has_down = (r + 1 < rows);
                        int cnt_interior = 3 + has_up + has_down;

                        {
                            int sum = state[r][0];
                            int cnt = 1;
                            if (has_up) {
                                sum += state[r - 1][0];
                                ++cnt;
                            }
                            if (has_down) {
                                sum += state[r + 1][0];
                                ++cnt;
                            }
                            if (cols > 1) {
                                sum += state[r][1];
                                ++cnt;
                            }
                            scratch[r][0] = sum / cnt;
                        }

                        if (cols > 2) {
                            c = 1;
                            int end = cols - 1;
                            while (c < end) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));
                                vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(&state[r][c]), vl);
                                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(&state[r][c - 1]), vl);
                                vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(&state[r][c + 1]), vl);

                                vs = __riscv_vadd_vv_i32m1(vs, vleft, vl);
                                vs = __riscv_vadd_vv_i32m1(vs, vright, vl);
                                if (has_up) {
                                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(&state[r - 1][c]), vl);
                                    vs = __riscv_vadd_vv_i32m1(vs, vup, vl);
                                }
                                if (has_down) {
                                    vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(&state[r + 1][c]), vl);
                                    vs = __riscv_vadd_vv_i32m1(vs, vdown, vl);
                                }
                                vs = __riscv_vdiv_vx_i32m1(vs, (int32_t)cnt_interior, vl);
                                __riscv_vse32_v_i32m1((int32_t *)(&scratch[r][c]), vs, vl);
                                c += (int)vl;
                            }
                        }

                        if (cols > 1) {
                            int last = cols - 1;
                            int sum = state[r][last];
                            int cnt = 1;
                            if (has_up) {
                                sum += state[r - 1][last];
                                ++cnt;
                            }
                            if (has_down) {
                                sum += state[r + 1][last];
                                ++cnt;
                            }
                            sum += state[r][last - 1];
                            ++cnt;
                            scratch[r][last] = sum / cnt;
                        }
                    }

                    for (r = 0; r < rows; ++r) {
                        c = 0;
                        while (c < cols) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(&scratch[r][c]), vl);
                            __riscv_vse32_v_i32m1((int32_t *)(&state[r][c]), v, vl);
                            c += (int)vl;
                        }
                    }
                }

                ++mu;
            }

            return 0;
        }

        ++steps;
    }

    return 0;
}
