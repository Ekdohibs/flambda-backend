(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* The units on which the rules have no least solution, with the tables
   of the compiler's schedule (FlambdaReaperScheduleSpec.v).

   This file is to be reviewed: the examples and the statements. The
   proofs are in FlambdaReaperScheduleExamplesProofs.v, which needs no
   review.

   The units of FlambdaReaperNoLeastSpec.v: [ExternalCallExample] with
   each of its four calls, its join of two closures with each of its two
   calls, and
   FlambdaReaperUnboxingRefinesClosuresPairedSpec.ExternalClosureExample.
   The tables of FlambdaReaperLeast.inflate on each (those of
   ExternalCallExample.tables and of ExternalClosureExample.tables) are
   a solution of the schedule ([schedule_examples_statement]), and each
   unit is of the fragment of the statements of
   FlambdaReaperScheduleSpec.v, so that its rebuild for those tables,
   with or without changes of calling convention, refines it
   ([schedule_examples_refine_statement]). None of them is of the
   fragment of the rebuild with unboxing ([local_unboxing] fails). *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaSemanticsSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperLeast
  FlambdaReaperNoLeastSpec FlambdaReaperScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesClosuresPairedSpec.
Import ListNotations.

(* ======================================================================== *)
(* The examples                                                             *)
(* ======================================================================== *)

Module ScheduleExamples.

(* The units of FlambdaReaperNoLeastSpec.v: [ExternalCallExample] with
   each of its calls, its join with each of its two calls, and
   [ExternalClosureExample]. *)
Definition units : list expr :=
  map ExternalCallExample.unit_expr ExternalCallExample.calls
  ++ map ExternalCallExample.join_expr
       [Indirect_unknown_arity; Indirect_known_arity None]
  ++ [FlambdaReaperUnboxingRefinesClosuresPairedSpec.ExternalClosureExample
      .unit_expr].

End ScheduleExamples.

(* The tables of [inflate] on the facts of each unit (those of
   ExternalCallExample.tables and of ExternalClosureExample.tables) are a
   solution of the schedule, where the rules have no least solution
   (FlambdaReaperNoLeastSpec.external_call_no_least_statement and the
   others). *)
Definition schedule_examples_statement : Prop :=
  ∀ e : expr,
    e ∈ ScheduleExamples.units ->
    schedule_solution FlambdaReaperUnboxing.Examples.no_local
      (traverse_unit Auto FlambdaReaperUnboxing.Examples.interface e)
      (inflate FlambdaReaperUnboxing.Examples.no_local
         (traverse_unit Auto FlambdaReaperUnboxing.Examples.interface e) 200
         empty_tables).

(* Each unit is of the fragment of the statements: its rebuild for those
   tables, with or without changes of calling convention, refines it. *)
Definition schedule_examples_refine_statement : Prop :=
  ∀ (e : expr) (preserve_direct_calls : bool),
    e ∈ ScheduleExamples.units ->
    let F := traverse_unit Auto FlambdaReaperUnboxing.Examples.interface e in
    let T := inflate FlambdaReaperUnboxing.Examples.no_local F 200
               empty_tables in
    program_refines_observably e
      (rebuild_unit_from_tables F T preserve_direct_calls e)
    ∧ program_refines_observably e
        (rebuild_unit_cc_from_tables F T (derive_cannot_change F T)
           (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface e)
           preserve_direct_calls e).
