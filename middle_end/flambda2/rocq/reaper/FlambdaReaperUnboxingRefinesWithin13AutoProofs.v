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

(* The proofs of the statements of
   FlambdaReaperUnboxingRefinesWithin13AutoSpec.v. Nothing here needs
   review. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionProofs
  FlambdaReaperRebuild FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperLeast FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin10Spec.
From OxCamlFlambda2 Require Import
  FlambdaReaperUnboxingRefinesWithin13AutoSpec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesWithin3Proofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module LP.
  Import FlambdaReaperLeastProofs.
  Abbreviation least_closed := least_closed (only parsing).
End LP.
Module W3P.
  Import FlambdaReaperUnboxingRefinesWithin3Proofs.
  Abbreviation P_alias := P_alias (only parsing).
  Abbreviation P_any_source := P_any_source (only parsing).
  Abbreviation in_unused := in_unused (only parsing).
End W3P.

Theorem add_apply_auto_facts : add_apply_auto_facts_statement.
Proof.
  intros env id n a ac code_deps cd Hl. split; [ reflexivity | ].
  eexists. split; [ reflexivity | ].
  unfold apply_dep_facts. cbn [ad_function_containing_apply_expr
    ad_apply_code_id ad_apply_closure ad_apply_call_witness].
  rewrite Hl. reflexivity.
Qed.

Theorem auto_direct_within : auto_direct_within_statement.
Proof.
  intros F T caller id n a x wit mc HL Hacc Hn Hu Hs Hc Hp Hid.
  pose proof (LP.least_closed _ _ _ HL) as Hcl.
  assert (Ha : s_alias (solution_of_tables (poisoned_tables F T)) a wit
               = true).
  { apply W3P.P_alias. left.
    exact (alias_accessor_source _ _ _ Hcl n x _ a wit Hacc Hs Hn Hc). }
  assert (Hm : s_alias (solution_of_tables (poisoned_tables F T)) mc x
               = true).
  { apply W3P.P_alias. left.
    exact (alias_propagate _ _ _ Hcl _ mc x Hid Hp). }
  assert (Hna : s_any_source (solution_of_tables (poisoned_tables F T)) n
                = false).
  { destruct (s_any_source (solution_of_tables (poisoned_tables F T)) n)
      eqn:E; [ | reflexivity ].
    apply W3P.P_any_source in E as [E | E]; [ congruence | ].
    apply W3P.in_unused in E as [_ E]. congruence. }
  unfold facts_poison_ok, auto_direct_facts, auto_widget_facts,
    auto_dep_facts.
  destruct caller as [c | ];
    cbn [alias_for_caller app facts_of_list f_alias f_use f_accessor
         f_constructor f_argument f_parameter f_propagate
         f_alias_if_any_source f_any_usage f_any_source f_any_source_if_used
         f_zero_alloc_source flat_map list_within forallb];
    rewrite ?Ha, ?Hm, ?Hna;
    repeat first [ rewrite orb_true_r | progress cbn [negb orb andb] ];
    reflexivity.
Qed.

Theorem auto_direct_within_example : auto_direct_within_example_statement.
Proof.
  unfold auto_direct_within_example_statement. cbv zeta.
  repeat match goal with
         | |- _ ∧ _ => split; [ vm_compute; reflexivity | ]
         end.
  vm_compute; reflexivity.
Qed.
