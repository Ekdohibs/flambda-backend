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

(* A change of calling convention by the first rebuild, in its narrowest
   form: code whose last parameter has no use, called directly with the
   flag [Auto], with no code in the table [cannot_change], so that the
   first rebuild deletes the parameter and the argument. What the
   traversal of the first rebuilt unit has that the traversal of the unit
   does not, and the renaming under which the unit passes
   [analysis_within_read].

   This file is to be reviewed: the examples and their statements. The
   proofs are in FlambdaReaperUnboxingRefinesWithin13CcProofs.v, which
   need no review.

   The first rebuild deletes the parameter of the code
   ([code_calling_convention_change]) and the argument of the call
   ([rebuild_apply_cc]); the arity of the code and of the call keep the
   group of the parameter, empty ([Unboxed_product []]). The traversal of
   the first rebuilt unit prepares the code with one parameter node less
   ([prepare_code]): the made nodes after it are those of the unit's
   traversal shifted by one. Its facts are the unit's, under that shift,
   but for those of the parameter deleted (its alias to its node, and the
   parameter facts of the witnesses at its position) and of the argument
   deleted, which it does not have: the witnesses of unknown arity keep
   their number, the group of the parameter being empty, and the
   parameters of the others keep their positions, the parameter deleted
   being the last.
   - [cc_trailing_param_example_statement] ([CcTrailingExample]): the
     unit is of the plain class but for [cannot_change] (no code in it),
     its tables are least and the constants have any usage; the code dep
     of the code has the parameter nodes [m 6] and [m 7] in the unit and
     [m 6] in the first rebuilt unit; the unit fails
     [analysis_within_read] with no renaming and passes it, and
     [analysis_within], with the renaming [shift] of the made nodes from
     [m 7] on.
   - [cc_leading_param_example_statement] ([CcLeadingExample]): the same
     unit with code that returns its second parameter, its first having
     no use: the first rebuild deletes the first parameter, before a kept
     one, and the parameter facts of the code after it change position
     (the witness of known arity takes the kept parameter at position 0,
     not 1). No renaming that [renaming_ok] allows takes the facts of the
     first rebuilt unit within the unit's ([analysis_within] and
     [analysis_within_read] fail for each): the read of the witness of
     known arity off the closure fixes the image of the witness, the
     parameter fact at position 0 of that witness fixes the image of the
     parameter node, and the alias of the kept parameter [x32] to it is
     not in the unit's tables. The compiler is not at stake: the check
     compares the analysis of the first rebuilt unit with that of the
     unit node by node and position by position, and a deletion before a
     kept parameter moves positions, which a renaming of nodes does not
     follow. FlambdaReaperUnboxingRefinesWithin14Spec.v has the check with
     the positions renamed as well, which this unit passes
     ([cc_leading_positions_example_statement]). *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperRebuild FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperLeast FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin9Spec.
Import ListNotations.

(* Code 20 returns its first parameter [x30]; its second, [x32], has no
   use. The unit binds the closure [x13] of the code and the empty blocks
   [x16] and [x15], and calls [x13] directly with [x15] and [x16]. *)
Module CcTrailingExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition code20 : code :=
  Code [30; 32] 31 6 7
    (make_code_metadata [Singleton Value; Singleton Value] [Singleton Value])
    (return_to 6 [Var 30]).

Definition call : apply_expr :=
  {| ap_callee := Var 13; ap_call_kind := Direct 20;
     ap_args := [Var 15; Var 16];
     ap_continuation := 1; ap_exn_continuation := 2;
     ap_exn_extra_args := [];
     ap_args_arity := [Singleton Value; Singleton Value];
     ap_return_arity := [Singleton Value] |}.

Definition unit_expr : expr :=
  Let_static [Bind_code 20 code20]
    (Let 13 Value (Closure_of_set 40 [(40, 20)] [])
       (Let 16 Value (Prim (Variadic (Make_block (Block_kind_values 0))) [])
          (Let 15 Value
             (Prim (Variadic (Make_block (Block_kind_values 0))) [])
             (Apply call)))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 80 with
  | Some T => T
  | None => empty_tables
  end.

Definition first : expr :=
  first_rebuild Auto interface unit_expr tables [] true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface first.

(* Each made node from [m 7] on to the next one. *)
Definition shift : list (node * node) :=
  map (fun k => (Node_made k, Node_made (Pos.succ k)))
    [7; 8; 9; 10; 11; 12; 13; 14; 15].

End CcTrailingExample.

Definition cc_trailing_param_example_statement : Prop :=
  plain_unit CcTrailingExample.unit_expr = true
  ∧ plain_rebuild CcTrailingExample.facts
      (solution_of_tables CcTrailingExample.tables) true
      (should_preserve_of_flag Auto) CcTrailingExample.unit_expr
    = true
  ∧ least_solution (fun _ => false) CcTrailingExample.facts
      CcTrailingExample.tables
  ∧ s_any_usage (solution_of_tables CcTrailingExample.tables)
      Node_all_constants
    = true
  ∧ option_map cd_params
      (lookup 20%positive
         (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
            CcTrailingExample.unit_expr))
    = Some [Node_made 6%positive; Node_made 7%positive]
  ∧ option_map cd_params
      (lookup 20%positive
         (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
            CcTrailingExample.first))
    = Some [Node_made 6%positive]
  ∧ renaming_ok CcTrailingExample.shift CcTrailingExample.unit_expr = true
  ∧ analysis_within_read (fun _ => false) [] CcTrailingExample.facts1
      CcTrailingExample.facts CcTrailingExample.tables
    = false
  ∧ analysis_within (fun _ => false) CcTrailingExample.shift
      CcTrailingExample.facts1 CcTrailingExample.facts
      CcTrailingExample.tables
    = true
  ∧ analysis_within_read (fun _ => false) CcTrailingExample.shift
      CcTrailingExample.facts1 CcTrailingExample.facts
      CcTrailingExample.tables
    = true.

(* Code 20 returns its second parameter [x32]; its first, [x30], has no
   use. The unit is that of [CcTrailingExample] with this code. *)
Module CcLeadingExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition code20 : code :=
  Code [30; 32] 31 6 7
    (make_code_metadata [Singleton Value; Singleton Value] [Singleton Value])
    (return_to 6 [Var 32]).

Definition unit_expr : expr :=
  Let_static [Bind_code 20 code20]
    (Let 13 Value (Closure_of_set 40 [(40, 20)] [])
       (Let 16 Value (Prim (Variadic (Make_block (Block_kind_values 0))) [])
          (Let 15 Value
             (Prim (Variadic (Make_block (Block_kind_values 0))) [])
             (Apply CcTrailingExample.call)))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 80 with
  | Some T => T
  | None => empty_tables
  end.

Definition first : expr :=
  first_rebuild Auto interface unit_expr tables [] true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface first.

End CcLeadingExample.

Definition cc_leading_param_example_statement : Prop :=
  plain_unit CcLeadingExample.unit_expr = true
  ∧ plain_rebuild CcLeadingExample.facts
      (solution_of_tables CcLeadingExample.tables) true
      (should_preserve_of_flag Auto) CcLeadingExample.unit_expr
    = true
  ∧ least_solution (fun _ => false) CcLeadingExample.facts
      CcLeadingExample.tables
  ∧ s_any_usage (solution_of_tables CcLeadingExample.tables)
      Node_all_constants
    = true
  ∧ option_map cd_params
      (lookup 20%positive
         (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
            CcLeadingExample.unit_expr))
    = Some [Node_made 6%positive; Node_made 7%positive]
  ∧ option_map cd_params
      (lookup 20%positive
         (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
            CcLeadingExample.first))
    = Some [Node_made 6%positive]
  ∧ (∀ r : list (node * node),
       renaming_ok r CcLeadingExample.unit_expr = true ->
       analysis_within (fun _ => false) r CcLeadingExample.facts1
         CcLeadingExample.facts CcLeadingExample.tables
       = false
       ∧ analysis_within_read (fun _ => false) r CcLeadingExample.facts1
           CcLeadingExample.facts CcLeadingExample.tables
         = false).
