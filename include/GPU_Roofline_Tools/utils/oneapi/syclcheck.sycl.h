#pragma once
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdlib>
#include <exception>

// Async exception handler: pass to sycl::queue constructor.
inline auto sycl_exception_handler = [](sycl::exception_list exceptions) {
    for (std::exception_ptr const& e : exceptions) {
        try {
            std::rethrow_exception(e);
        } catch (sycl::exception const& ex) {
            fprintf(stderr, "[ERR!] SYCL async exception: %s\n", ex.what());
            exit(1);
        }
    }
};

// Wrap synchronous SYCL calls that may throw.
#define syclErrchk(expr)                                                        \
    try { expr; }                                                               \
    catch (sycl::exception const& e) {                                          \
        fprintf(stderr, "[ERR!] SYCL exception at %s:%d: %s\n",               \
                __FILE__, __LINE__, e.what());                                  \
        exit(1);                                                                \
    }
