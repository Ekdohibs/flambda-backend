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

(* The proofs of FlambdaReaperUnboxingRefinesWithin15Spec.v. Nothing here
   needs review.

   In least tables a node is an alias of each of its sources, and a usage
   of a node an alias of it, through aliases of the tables
   (FlambdaReaperUnboxingRefinesWithin13Proofs.v). A witness [k] that
   [witness_may_change] accepts and that is a source of a node [x] that
   reads its code id into a node with a use has a use; so it has no any
   usage ([witness_any_usage]), [x] is among its usages, [x] has no any
   source where [k] reaches it ([witness_any_source_usage]), and no
   source of [x] that has a source is other than [k]
   ([witness_other_source]). So, where a rule matches the argument of [x]
   with the parameter of a witness [y] that has a source, [k] is a
   source of [y] if and only if it is one of [x] ([reach_same]), and the
   map moves the two positions alike. The proof reads of the tables only
   that they are closed and have these chains ([reach_same_g],
   [reached_positions_ok_g]), which the tables of the schedule also have
   (FlambdaReaperUnboxingRefinesWithin18Proofs.v).

   The premises on witnesses hold of the traversal: with [Auto], by the
   invariant [AutoWitnesses.winv] of
   FlambdaReaperUnboxingRefinesWithin14WitnessProofs.v (every node given
   an argument has its code id read into a node with any usage); with
   every flag, by [param_inv] of
   FlambdaReaperUnboxingRefinesWithin15ParamsProofs.v (every node given a
   parameter gives a code id that has any source). The examples are
   computed, the least tables proved by [check_least_sound] and given to
   the statements rather than found by unification. *)

From Stdlib Require Import ZArith List Bool PeanoNat.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperLocalFields
  FlambdaReaperLocalFieldsSpec
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin13CcSpec
  FlambdaReaperUnboxingRefinesWithin14Spec
  FlambdaReaperUnboxingRefinesWithin15Spec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs
  FlambdaReaperCallingConventionsSpec
  FlambdaReaperCallingConventionsProofs FlambdaReaperNeverReturnsSpec
  FlambdaReaperUnboxingRefinesWithin2Proofs
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin13Proofs
  FlambdaReaperUnboxingRefinesWithin14Proofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin14WitnessProofs
  FlambdaReaperUnboxingRefinesWithin15ParamsProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module LP.
  Import FlambdaReaperLeastProofs.
  Abbreviation least_closed := least_closed (only parsing).
  Abbreviation least_derivable := least_derivable (only parsing).
  Abbreviation check_least_sound := check_least_sound (only parsing).
End LP.
Module CCP.
  Import FlambdaReaperCallingConventionsProofs.
  Abbreviation code_id_read_with_usage_iff :=
    code_id_read_with_usage_iff (only parsing).
  Abbreviation witness_any_usage_closed :=
    witness_any_usage_closed (only parsing).
  Abbreviation witness_other_source_closed :=
    witness_other_source_closed (only parsing).
  Abbreviation witness_any_source_usage_closed :=
    witness_any_source_usage_closed (only parsing).
  Abbreviation in_derived_by_code_id_of_witness :=
    in_derived_by_code_id_of_witness (only parsing).
End CCP.
Module W2P.
  Import FlambdaReaperUnboxingRefinesWithin2Proofs.
  Abbreviation pull_tables_pulls := pull_tables_pulls (only parsing).
  Abbreviation pl_usages := pl_usages (only parsing).
  Abbreviation pl_any_usage := pl_any_usage (only parsing).
  Abbreviation pl_sources := pl_sources (only parsing).
  Abbreviation pl_any_source := pl_any_source (only parsing).
End W2P.
Module W3P.
  Import FlambdaReaperUnboxingRefinesWithin3Proofs.
  Abbreviation facts_poison_graph := facts_poison_graph (only parsing).
End W3P.
Module W13P.
  Import FlambdaReaperUnboxingRefinesWithin13Proofs.
  Abbreviation chain := chain (only parsing).
  Abbreviation ch_step := ch_step (only parsing).
  Abbreviation usages_chain := usages_chain (only parsing).
  Abbreviation sources_chain := sources_chain (only parsing).
  Abbreviation chain_any_source := chain_any_source (only parsing).
  Abbreviation chain_sources := chain_sources (only parsing).
End W13P.
Module W14P.
  Import FlambdaReaperUnboxingRefinesWithin14Proofs.
  Abbreviation moved_argument := moved_argument (only parsing).
  Abbreviation moved_parameter := moved_parameter (only parsing).
  Abbreviation positions_flow3_refines_cc :=
    positions_flow3_refines_cc (only parsing).
  Abbreviation positions_flow3_observably_local :=
    positions_flow3_observably_local (only parsing).
  Abbreviation positions_flow3_refines_observably :=
    positions_flow3_refines_observably (only parsing).
  Abbreviation positions_never_refines_cc :=
    positions_never_refines_cc (only parsing).
  Abbreviation positions_never_observably_local :=
    positions_never_observably_local (only parsing).
  Abbreviation positions_never_refines_observably :=
    positions_never_refines_observably (only parsing).
End W14P.
Module AW.
  Import FlambdaReaperUnboxingRefinesWithin14WitnessProofs.AutoWitnesses.
  Abbreviation winv_traverse_unit := winv_traverse_unit (only parsing).
  Abbreviation wi_args := wi_args (only parsing).
  Abbreviation wi_called := wi_called (only parsing).
End AW.
Module W10S.
  Import FlambdaReaperUnboxingRefinesWithin10SimProofs.
  Abbreviation fol_argument := fol_argument (only parsing).
  Abbreviation fol_accessor := fol_accessor (only parsing).
  Abbreviation fol_any_usage := fol_any_usage (only parsing).
  Abbreviation fol_parameter := fol_parameter (only parsing).
  Abbreviation fol_constructor := fol_constructor (only parsing).
  Abbreviation fol_any_source := fol_any_source (only parsing).
End W10S.
Module W15PP.
  Import FlambdaReaperUnboxingRefinesWithin15ParamsProofs.
  Abbreviation param_inv_traverse_unit :=
    param_inv_traverse_unit (only parsing).
End W15PP.
Module UE.
  Import FlambdaReaperUnboxing.Examples.
  Abbreviation interface := interface (only parsing).
  Abbreviation no_local := no_local (only parsing).
End UE.

(* ======================================================================== *)
(* Chains in tables with chains of aliases                                  *)
(* ======================================================================== *)

(* The tables need only be closed and have the chains of aliases of
   FlambdaReaperUnboxingRefinesWithin13Proofs.v: a usage [u] of [b] is an
   alias of [b], and a node is an alias of each of its sources. Least
   tables have them ([reach_same]), and so do the tables of the schedule
   (FlambdaReaperUnboxingRefinesWithin18Proofs.v). *)
Section ReachGen.

Variable F : facts.
Variable T : tables.

Local Abbreviation S := (solution_of_tables T).

Lemma chain_trans (p q s : node) :
  W13P.chain T p q -> W13P.chain T q s -> W13P.chain T p s.
Proof.
  induction 1 as [x | x y z Hxy Hc IH]; intros H; [ exact H | ].
  exact (W13P.ch_step T x y s Hxy (IH H)).
Qed.

Hypothesis Hc : closed (fun _ => false) (graph_of_facts F) S.

Lemma chain_has_usage_g (p q : node) :
  W13P.chain T p q -> s_has_usage S p = true -> s_has_usage S q = true.
Proof.
  induction 1 as [x | x y z Hxy Hch IH]; intros H; [ exact H | ].
  exact (IH (has_usage_alias _ _ _ Hc x y H Hxy)).
Qed.

Lemma chain_any_usage_g (p q : node) :
  W13P.chain T p q -> s_any_usage S p = true -> s_any_usage S q = true.
Proof.
  induction 1 as [x | x y z Hxy Hch IH]; intros H; [ exact H | ].
  exact (IH (any_usage_alias _ _ _ Hc x y H Hxy)).
Qed.

(* A usage of the start of a chain with no any usage at its end is one of
   its end. *)
Lemma chain_usages_g (p q u : node) :
  W13P.chain T p q -> s_usages S p u = true -> s_any_usage S q = false ->
  s_usages S q u = true.
Proof.
  induction 1 as [x | x y z Hxy Hch IH]; intros H Hq; [ exact H | ].
  assert (Hy : s_any_usage S y = false).
  { destruct (s_any_usage S y) eqn:E; [ | reflexivity ].
    rewrite (chain_any_usage_g _ _ Hch E) in Hq. discriminate. }
  assert (Hx : s_any_usage S x = false).
  { destruct (s_any_usage S x) eqn:E; [ | reflexivity ].
    rewrite (any_usage_alias _ _ _ Hc x y E Hxy) in Hy. discriminate. }
  exact (IH (usages_alias _ _ _ Hc x y u H Hx Hxy Hy) Hq).
Qed.

Hypothesis Huc : ∀ b u, s_usages S b u = true -> W13P.chain T u b.
Hypothesis Hsc : ∀ x s, s_sources S x s = true -> W13P.chain T x s.

(* Where a rule matches the argument of [x] with the parameter of [y], a
   witness that [witness_may_change] accepts is a source of [y] if and
   only if it is one of [x]. Where the witness [k] is a source of [x],
   [x] has no any source: else the rule [witness_any_source_usage] of
   [cannot_change_witness_calling_convention] would reach [k], which has
   [x] among its usages. In least tables a node with a source has no any
   source ([sources_no_any_source]); the tables of the schedule may keep
   a source concluded before the node had any source. *)
Lemma reach_same_g (x y k : node) :
  code_id_read_with_usage F T x = true ->
  (∃ f i, In (f, i, x) (f_argument F)) ->
  (∃ i t, In (y, i, t) (f_parameter F)) ->
  s_has_source S y = true ->
  ((s_usages S y x = true ∧ s_any_usage S y = false)
   ∨ (s_sources S x y = true ∧ s_any_source S x = false)) ->
  witness_may_change F T k = true ->
  s_sources S y k = s_sources S x k.
Proof.
  intros Hcall [f [i Harg]] [j [t Hpar]] Hys Hm Hk.
  apply CCP.code_id_read_with_usage_iff in Hcall as [v [Hv Hvu]].
  assert (Hxu : s_has_usage S x = true)
    by exact (has_usage_accessor _ _ _ Hc v _ x Hvu Hv).
  assert (Hw : s_has_usage S k = true ->
               cannot_change_witness_calling_convention F T k = false).
  { intros Hku. unfold witness_may_change in Hk. rewrite Hku in Hk.
    cbn [andb] in Hk. apply negb_true_iff in Hk. exact Hk. }
  assert (Hnau : s_has_usage S k = true -> s_any_usage S k = false).
  { intros Hku. destruct (s_any_usage S k) eqn:E; [ | reflexivity ].
    pose proof (Hw Hku) as Hw'.
    rewrite (CCP.witness_any_usage_closed F T k E) in Hw'. discriminate. }
  destruct (s_sources S y k) eqn:Ey, (s_sources S x k) eqn:Ex;
    try reflexivity; exfalso.
  - (* [k] is a source of [y], so of [x]. *)
    pose proof (Hsc y k Ey) as Hyk.
    destruct Hm as [[Hu Hnu] | [Hs Hns]].
    + pose proof (Huc y x Hu) as Hxy.
      destruct (s_any_source S x) eqn:Ea.
      * pose proof (chain_trans _ _ _ Hxy Hyk) as Hxk.
        pose proof (chain_has_usage_g _ _ Hxk Hxu) as Hku.
        pose proof (Hw Hku) as Hw'.
        rewrite (CCP.witness_any_source_usage_closed F T k x v
                   (chain_usages_g _ _ _ Hyk Hu (Hnau Hku)) Ea Hv Hvu)
          in Hw'.
        discriminate.
      * rewrite (W13P.chain_sources F T Hc x y k Hxy Ey Ea) in Ex.
        discriminate.
    + rewrite (W13P.chain_sources F T Hc x y k (Hsc x y Hs) Ey Hns) in Ex.
      discriminate.
  - (* [k] is a source of [x], so of [y]. *)
    pose proof (Hsc x k Ex) as Hxk.
    pose proof (chain_has_usage_g _ _ Hxk Hxu) as Hku.
    pose proof (Hnau Hku) as Hkn.
    pose proof (Hw Hku) as Hw'.
    assert (Hxn : s_any_usage S x = false).
    { destruct (s_any_usage S x) eqn:E; [ | reflexivity ].
      rewrite (chain_any_usage_g _ _ Hxk E) in Hkn. discriminate. }
    assert (Hkx : s_usages S k x = true).
    { apply (chain_usages_g x k x Hxk); [ | exact Hkn ].
      exact (usages_argument _ _ _ Hc f i x Harg Hxn). }
    assert (Hxa : s_any_source S x = false).
    { destruct (s_any_source S x) eqn:Ea; [ | reflexivity ].
      rewrite (CCP.witness_any_source_usage_closed F T k x v Hkx Ea Hv Hvu)
        in Hw'.
      discriminate. }
    assert (Hone : ∀ s, s_sources S x s = true -> s_has_source S s = true ->
                   s = k).
    { intros s Hxs Hss. destruct (node_eq_dec s k) as [-> | Hne];
        [ reflexivity | ].
      rewrite (CCP.witness_other_source_closed F T k x s v Hkx Hxs Hss Hne
                 Hv Hvu) in Hw'.
      discriminate. }
    assert (Hxy : W13P.chain T x y).
    { destruct Hm as [[Hu _] | [Hs _]];
        [ exact (Huc y x Hu) | exact (Hsc x y Hs) ]. }
    assert (Hya : s_any_source S y = false).
    { destruct (s_any_source S y) eqn:E; [ | reflexivity ].
      rewrite (W13P.chain_any_source F T Hc x y Hxy E) in Hxa.
      discriminate. }
    assert (Hyy : s_sources S y y = true)
      by exact (sources_parameter _ _ _ Hc t j y Hpar Hya).
    assert (Hxy' : s_sources S x y = true)
      by exact (W13P.chain_sources F T Hc x y y Hxy Hyy Hxa).
    pose proof (Hone y Hxy' Hys) as Hyk. subst y. congruence.
Qed.

End ReachGen.

(* ======================================================================== *)
(* Chains in least tables                                                   *)
(* ======================================================================== *)

Section Reach.

Variable F : facts.
Variable T : tables.
Hypothesis HL : least_solution (fun _ => false) F T.

Local Abbreviation S := (solution_of_tables T).

(* A node with a source has no any source. *)
Lemma sources_no_any_source (x s : node) :
  s_sources S x s = true -> s_any_source S x = false.
Proof.
  intros H.
  pose proof (LP.least_derivable _ _ _ HL (Atom_sources x s) H) as D.
  remember (Atom_sources x s) as a eqn:Ea.
  destruct D; try discriminate Ea; injection Ea as Hx Hs; subst;
    assumption.
Qed.

Lemma reach_same (x y k : node) :
  code_id_read_with_usage F T x = true ->
  (∃ f i, In (f, i, x) (f_argument F)) ->
  (∃ i t, In (y, i, t) (f_parameter F)) ->
  s_has_source S y = true ->
  ((s_usages S y x = true ∧ s_any_usage S y = false)
   ∨ (s_sources S x y = true ∧ s_any_source S x = false)) ->
  witness_may_change F T k = true ->
  s_sources S y k = s_sources S x k.
Proof.
  exact (reach_same_g F T (LP.least_closed _ _ _ HL) (W13P.usages_chain F T HL)
           (W13P.sources_chain F T HL) x y k).
Qed.

End Reach.

(* ======================================================================== *)
(* The map                                                                  *)
(* ======================================================================== *)

Lemma find_map_node (f : node -> list (nat * nat)) (l : list node)
    (x : node) :
  In x l ->
  find (fun p => node_eqb (fst p) x) (map (fun y => (y, f y)) l)
  = Some (x, f x).
Proof.
  induction l as [ | y l IH]; intros H; [ destruct H | ].
  cbn [map find fst]. destruct (node_eqb y x) eqn:E.
  - apply node_eqb_eq in E. subst y. reflexivity.
  - apply IH. destruct H as [-> | H]; [ | exact H ].
    rewrite node_eqb_refl in E. discriminate.
Qed.

Lemma moved_reached (r : list (node * node)) (T : tables)
    (K : list (node * list bool)) (F1 : facts) (x : node) (i : nat) :
  In x (witness_nodes F1) ->
  moved (reached_position_map r T K F1) x i
  = match find (fun p => Nat.eqb (fst p) i)
            (reached_positions T K (renamed r x)) with
    | Some (_, j) => j
    | None => i
    end.
Proof.
  intros H. unfold moved, reached_position_map.
  rewrite (find_map_node _ _ _ H). reflexivity.
Qed.

Lemma reached_positions_ext (T : tables) (K : list (node * list bool))
    (x y : node) :
  (∀ p, In p K ->
     s_sources (solution_of_tables T) y (fst p)
     = s_sources (solution_of_tables T) x (fst p)) ->
  reached_positions T K y = reached_positions T K x.
Proof.
  intros H. unfold reached_positions.
  assert (E : find (fun p => s_sources (solution_of_tables T) y (fst p)) K
              = find (fun p => s_sources (solution_of_tables T) x (fst p)) K).
  { induction K as [ | p K IH]; [ reflexivity | ].
    cbn [find]. rewrite (H p (or_introl eq_refl)).
    destruct (s_sources _ x (fst p)); [ reflexivity | ].
    apply IH. intros q Hq. exact (H q (or_intror Hq)). }
  rewrite E. reflexivity.
Qed.

Lemma in_witness_argument (F1 : facts) (f w : node) (i : nat) :
  In (f, i, w) (f_argument F1) -> In w (witness_nodes F1).
Proof.
  intros H. unfold witness_nodes. apply in_or_app. left.
  apply in_map_iff. exists (f, i, w). split; [ reflexivity | exact H ].
Qed.

Lemma in_witness_parameter (F1 : facts) (b t : node) (i : nat) :
  In (b, i, t) (f_parameter F1) -> In b (witness_nodes F1).
Proof.
  intros H. unfold witness_nodes. apply in_or_app. right.
  apply in_map_iff. exists (b, i, t). split; [ reflexivity | exact H ].
Qed.

(* The relations of the tables [read_tables] that the rules on positions
   read are those of the unit's tables. *)
Lemma read_any_source_false (is_local : field -> bool) (F : facts)
    (T : tables) (FF : facts) (n : node) :
  s_any_source (solution_of_tables (read_tables is_local F T FF)) n = false ->
  s_any_source (solution_of_tables T) n = false.
Proof.
  cbn [solution_of_tables s_any_source read_tables t_any_source].
  unfold mem_node. rewrite existsb_app. intros H.
  apply orb_false_iff in H. exact (proj1 H).
Qed.

(* ======================================================================== *)
(* The map meets [moved_positions_ok]                                       *)
(* ======================================================================== *)

(* [reached_positions_ok_statement] for tables that are closed and have
   the chains of aliases. *)
Lemma reached_positions_ok_g (is_local : field -> bool)
    (r : list (node * node)) (K : list (node * list bool)) (F1 F : facts)
    (T : tables) :
  closed (fun _ => false) (graph_of_facts F) (solution_of_tables T) ->
  (∀ b u, s_usages (solution_of_tables T) b u = true ->
     W13P.chain T u b) ->
  (∀ x s, s_sources (solution_of_tables T) x s = true ->
     W13P.chain T x s) ->
  argument_witnesses_called F T = true ->
  parameter_witnesses_sourced F T = true ->
  forallb (fun p => witness_may_change F T (fst p)) K = true ->
  analysis_within_read is_local r
    (move_positions (reached_position_map r T K F1) F1) F T
  = true ->
  analysis_within_pos is_local r (reached_position_map r T K F1) F1 F T
  = true.
Proof.
  intros Hc Huc Hsc Hargs Hpars HK Hw.
  unfold analysis_within_pos. rewrite Hw. cbn [andb].
  pose proof Hw as Hfp. unfold analysis_within_read in Hfp.
  apply andb_true_iff in Hfp as [_ Hfp].
  destruct (W3P.facts_poison_graph is_local r _ F T Hfp)
    as [_ [_ [_ [_ [Hga [Hgp _]]]]]].
  set (pm := reached_position_map r T K F1) in *.
  pose proof (W2P.pull_tables_pulls r
                (read_tables is_local F T
                   (rename_facts r (move_positions pm F1)))) as Hpl.
  unfold moved_positions_ok. apply forallb_forall.
  intros [[f i] w] Harg. apply forallb_forall.
  intros [[b i'] t] Hpar. cbv beta iota.
  apply orb_true_iff.
  match goal with
  | |- negb ?c = true ∨ _ => destruct c eqn:Em; [ right | left; reflexivity ]
  end.
  apply andb_true_iff in Em as [Hi Hmatch]. apply Nat.eqb_eq in Hi.
  subst i'.
  rewrite (W2P.pl_usages _ _ _ Hpl), (W2P.pl_any_usage _ _ _ Hpl),
    (W2P.pl_sources _ _ _ Hpl) in Hmatch.
  (* The match in the unit's tables. *)
  assert (Hm : (s_usages (solution_of_tables T) (renamed r b) (renamed r w)
                = true
                ∧ s_any_usage (solution_of_tables T) (renamed r b) = false)
               ∨ (s_sources (solution_of_tables T) (renamed r w)
                    (renamed r b) = true
                  ∧ s_any_source (solution_of_tables T) (renamed r w)
                    = false)).
  { apply orb_true_iff in Hmatch as [Hu | Hs].
    - apply andb_true_iff in Hu as [Hu Hnu]. apply negb_true_iff in Hnu.
      left. split; [ exact Hu | exact Hnu ].
    - apply andb_true_iff in Hs as [Hs Hns]. apply negb_true_iff in Hns.
      rewrite (W2P.pl_any_source _ _ _ Hpl) in Hns.
      right. split; [ exact Hs | ].
      exact (read_any_source_false is_local F T _ _ Hns). }
  (* The node of [w] in the unit is given an argument, that of [b] a
     parameter. *)
  pose proof (Hga _ _ _ (W14P.moved_argument pm F1 f w i Harg)) as Ha.
  pose proof (Hgp _ _ _ (W14P.moved_parameter pm F1 b t i Hpar)) as Hp.
  cbn [FlambdaReaperUnboxingRefinesWithin3Proofs.poison_graph g_argument
       g_parameter graph_of_facts] in Ha, Hp.
  assert (Hax : ∃ f' i', In (f', i', renamed r w) (f_argument F)).
  { destruct Ha as [Ha | Ha]; [ eexists; eexists; exact Ha | ].
    unfold poison_argument_ok in Ha.
    apply andb_true_iff in Ha as [Ha _]. apply andb_true_iff in Ha as [Ha _].
    apply andb_true_iff in Ha as [_ Ha]. apply existsb_exists in Ha.
    destruct Ha as [[[f' i'] w'] [Hin Ht]].
    apply andb_true_iff in Ht as [_ Ht]. apply node_eqb_eq in Ht. subst w'.
    exists f', i'. exact Hin. }
  assert (Hcall : code_id_read_with_usage F T (renamed r w) = true).
  { destruct Hax as [f' [i' Hin]]. unfold argument_witnesses_called in Hargs.
    rewrite forallb_forall in Hargs. exact (Hargs _ Hin). }
  assert (Hys : s_has_source (solution_of_tables T) (renamed r b) = true).
  { unfold parameter_witnesses_sourced in Hpars.
    rewrite forallb_forall in Hpars. exact (Hpars _ Hp). }
  unfold pm.
  rewrite (moved_reached r T K F1 b i (in_witness_parameter F1 b t i Hpar)),
    (moved_reached r T K F1 w i (in_witness_argument F1 f w i Harg)).
  rewrite (reached_positions_ext T K (renamed r w) (renamed r b)).
  - apply Nat.eqb_refl.
  - intros p Hin. rewrite forallb_forall in HK.
    apply (reach_same_g F T Hc Huc Hsc (renamed r w) (renamed r b) (fst p)
             Hcall Hax
             (ex_intro _ (moved pm b i) (ex_intro _ (renamed r t) Hp))
             Hys Hm).
    exact (HK p Hin).
Qed.

Theorem reached_positions_ok : reached_positions_ok_statement.
Proof.
  intros is_local r K F1 F T HL.
  exact (reached_positions_ok_g is_local r K F1 F T (LP.least_closed _ _ _ HL)
           (W13P.usages_chain F T HL) (W13P.sources_chain F T HL)).
Qed.

Theorem traverse_arguments_called : traverse_arguments_called_statement.
Proof.
  intros is_local u e T Hcl.
  pose proof (check_closed_sound is_local _ T Hcl) as Hc.
  pose proof (AW.winv_traverse_unit u e) as Hinv.
  unfold argument_witnesses_called. apply forallb_forall.
  intros [[f i] w] Hin. cbv beta iota.
  rewrite traverse_unit_acc_facts in Hin |- *.
  apply W10S.fol_argument in Hin.
  destruct (AW.wi_args _ Hinv _ _ _ Hin) as [c Hc'].
  pose proof (AW.wi_called _ Hinv _ _ Hc') as Hu.
  apply CCP.code_id_read_with_usage_iff. exists c. split.
  - cbn [graph_of_facts g_accessor]. apply W10S.fol_accessor. exact Hc'.
  - apply (has_usage_any _ _ _ Hc). apply (any_usage_input _ _ _ Hc).
    cbn [graph_of_facts g_any_usage]. apply W10S.fol_any_usage. exact Hu.
Qed.

Theorem traverse_parameters_sourced :
  traverse_parameters_sourced_statement.
Proof.
  intros flag is_local u e T Hcl.
  pose proof (check_closed_sound is_local _ T Hcl) as Hc.
  pose proof (W15PP.param_inv_traverse_unit flag u e) as Hinv.
  unfold parameter_witnesses_sourced. apply forallb_forall.
  intros [[b i] t] Hin. cbv beta iota.
  rewrite traverse_unit_acc_facts in Hin.
  apply W10S.fol_parameter in Hin.
  destruct (Hinv b i t Hin) as (id & Hcons & Hany).
  apply (has_source_constructor _ _ _ Hc (Node_code_id id)
           Field_code_id_of_call_witness b).
  - apply (has_source_any _ _ _ Hc). apply (any_source_input _ _ _ Hc).
    rewrite traverse_unit_acc_facts.
    cbn [graph_of_facts g_any_source]. apply W10S.fol_any_source.
    exact Hany.
  - rewrite traverse_unit_acc_facts.
    cbn [graph_of_facts g_constructor]. apply W10S.fol_constructor.
    exact Hcons.
Qed.

Theorem changed_witness_may_change : changed_witness_may_change_statement.
Proof.
  intros F T cannot_change k id Hcc Hin Hnot.
  unfold witness_may_change.
  destruct (s_has_usage (solution_of_tables T) k
            && cannot_change_witness_calling_convention F T k) eqn:E;
    [ | reflexivity ].
  exfalso. apply andb_true_iff in E as [Hu Hw].
  assert (Hd : In (Node_code_id id) (derived_by_code_id_of_witness F T)).
  { apply CCP.in_derived_by_code_id_of_witness.
    exists k. split; [ exact Hin | split; [ exact Hu | exact Hw ] ]. }
  unfold check_cc_closed, check_code_id_of_witness in Hcc.
  apply andb_true_iff in Hcc as [Hcc _]. rewrite forallb_forall in Hcc.
  rewrite (Hcc _ Hd) in Hnot. discriminate.
Qed.

Lemma changed_witnesses_may_change (F : facts) (T : tables)
    (cannot_change : list node) (cds : finite_map code_dep) (e : expr) :
  forallb (fun p => witness_may_change F T (fst p))
    (changed_witnesses F T cannot_change cds e)
  = true.
Proof.
  apply forallb_forall. intros p Hp. unfold changed_witnesses in Hp.
  apply in_flat_map in Hp as [[id change] [_ Hp]].
  destruct (kept_of_change change) as [keep | ]; [ | destruct Hp ].
  destruct (lookup id cds) as [cd | ]; [ | destruct Hp ].
  destruct (witness_may_change F T (cd_known_arity_call_witness cd)) eqn:E;
    [ | destruct Hp ].
  destruct Hp as [<- | []]. exact E.
Qed.

Theorem cc_positions_within : cc_positions_within_statement.
Proof.
  intros flag is_local u e T cannot_change pdc r HL Ha Hp Hw.
  exact (reached_positions_ok is_local r _ _ _ T HL Ha Hp
           (changed_witnesses_may_change _ T cannot_change _ e) Hw).
Qed.

(* ======================================================================== *)
(* The plain class                                                          *)
(* ======================================================================== *)

Lemma move_positions_id (pm : position_map) (F : facts) :
  (∀ w i, moved pm w i = i) -> move_positions pm F = F.
Proof.
  intros Hid.
  destruct F as [al us ac co args params pr ai au as_ asu za].
  unfold move_positions. cbn [f_alias f_use f_accessor f_constructor
    f_argument f_parameter f_propagate f_alias_if_any_source f_any_usage
    f_any_source f_any_source_if_used f_zero_alloc_source].
  assert (Ha : map (fun '(a, i, w) => (a, moved pm w i, w)) args = args).
  { induction args as [ | [[a i] w] l IH ]; [ reflexivity | ].
    cbn [map]. rewrite IH, Hid. reflexivity. }
  assert (Hb : map (fun '(b, i, t) => (b, moved pm b i, t)) params = params).
  { induction params as [ | [[b i] t] l IH ]; [ reflexivity | ].
    cbn [map]. rewrite IH, Hid. reflexivity. }
  rewrite Ha, Hb. reflexivity.
Qed.

Lemma moved_positions_ok_id (pm : position_map) (F1 : facts)
    (S : solution) :
  (∀ w i, moved pm w i = i) -> moved_positions_ok pm F1 S = true.
Proof.
  intros Hid. unfold moved_positions_ok. apply forallb_forall.
  intros [[f i] w] _. apply forallb_forall. intros [[b i'] t] _.
  cbv beta iota. rewrite !Hid, Nat.eqb_refl, orb_true_r. reflexivity.
Qed.

Theorem cc_positions_plain : cc_positions_plain_statement.
Proof.
  intros flag is_local u e T cannot_change pdc r Hall.
  assert (Hn : ∀ id md,
            code_calling_convention_change (solution_of_tables T)
              (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
              (static_names code_ids_bound e) id md
            = Not_changing_calling_convention).
  { intros id md.
    unfold code_calling_convention_change, cannot_change_calling_convention.
    cbv beta.
    destruct (among id (static_names code_ids_bound e)) eqn:E;
      [ | reflexivity ].
    rewrite (Hall id E). reflexivity. }
  assert (HK : changed_witnesses (traverse_unit flag u e) T cannot_change
                 (unit_code_deps flag u e) e
               = []).
  { unfold changed_witnesses, unit_calling_convention_changes.
    induction (bound_code_metadata e) as [ | [id md] l IH];
      [ reflexivity | ].
    cbn [map flat_map]. rewrite Hn. exact IH. }
  assert (Hid : ∀ w i,
             moved (cc_position_map flag u e T cannot_change pdc r) w i = i).
  { intros w i. unfold cc_position_map. rewrite HK. unfold moved.
    destruct (find _ _) as [[y l] | ] eqn:E; [ | reflexivity ].
    apply find_some in E as [Hin _]. unfold reached_position_map in Hin.
    apply in_map_iff in Hin as [x [Hx _]]. injection Hx as _ <-.
    reflexivity. }
  unfold analysis_within_pos.
  rewrite (move_positions_id _ _ Hid), (moved_positions_ok_id _ _ _ Hid).
  apply andb_true_r.
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem cc_positions_flow3_refines_cc :
  cc_positions_flow3_refines_cc_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hfrag Hclosed Hlrs Hfrag1 Hok HL Ha Hp Hw Hcalls Hcheck.
  exact (W14P.positions_flow3_refines_cc flag is_local u e T cannot_change
           dominated to_unbox pdc nr r _ Hslots Hfrag Hclosed Hlrs Hfrag1 Hok
           (cc_positions_within flag is_local u e T cannot_change pdc r HL Ha
              Hp Hw)
           Hcalls Hcheck).
Qed.

Theorem cc_positions_flow3_observably_local :
  cc_positions_flow3_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
    HL Ha Hp Hw Hcalls Hcheck.
  exact (W14P.positions_flow3_observably_local flag is_local u e T
           cannot_change dominated to_unbox pdc nr r _ Hslots Hfrag Hany Hrk
           Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
           (cc_positions_within flag is_local u e T cannot_change pdc r HL Ha
              Hp Hw)
           Hcalls Hcheck).
Qed.

Theorem cc_positions_flow3_refines_observably :
  cc_positions_flow3_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HL Ha Hp Hw Hcalls Hcheck.
  exact (W14P.positions_flow3_refines_observably flag is_local u e T
           cannot_change dominated to_unbox pdc nr r _ Hslots Hproj Hfrag Hany
           Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
           (cc_positions_within flag is_local u e T cannot_change pdc r HL Ha
              Hp Hw)
           Hcalls Hcheck).
Qed.

Theorem cc_positions_never_refines_cc :
  cc_positions_never_refines_cc_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hfrag Hclosed Hlrs Hfrag1 Hok HL Ha Hp Hw Hcalls Hcheck.
  exact (W14P.positions_never_refines_cc flag is_local u e T cannot_change
           dominated to_unbox pdc r _ Hslots Hfrag Hclosed Hlrs Hfrag1 Hok
           (cc_positions_within flag is_local u e T cannot_change pdc r HL Ha
              Hp Hw)
           Hcalls Hcheck).
Qed.

Theorem cc_positions_never_observably_local :
  cc_positions_never_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
    HL Ha Hp Hw Hcalls Hcheck.
  exact (W14P.positions_never_observably_local flag is_local u e T
           cannot_change dominated to_unbox pdc r _ Hslots Hfrag Hany Hrk Hwf
           Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
           (cc_positions_within flag is_local u e T cannot_change pdc r HL Ha
              Hp Hw)
           Hcalls Hcheck).
Qed.

Theorem cc_positions_never_refines_observably :
  cc_positions_never_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HL Ha Hp Hw Hcalls Hcheck.
  exact (W14P.positions_never_refines_observably flag is_local u e T
           cannot_change dominated to_unbox pdc r _ Hslots Hproj Hfrag Hany
           Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
           (cc_positions_within flag is_local u e T cannot_change pdc r HL Ha
              Hp Hw)
           Hcalls Hcheck).
Qed.

Theorem cc_positions_auto_refines_observably :
  cc_positions_auto_refines_observably_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HL Hw Hcalls Hcheck.
  exact (cc_positions_flow3_refines_observably Auto is_local u e T
           cannot_change dominated to_unbox pdc nr r Hslots Hproj Hfrag Hany
           Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok HL
           (traverse_arguments_called (fun _ => false) u e T (proj1 HL))
           (traverse_parameters_sourced Auto (fun _ => false) u e T
              (proj1 HL))
           Hw Hcalls Hcheck).
Qed.

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

Theorem cc_positions_example : cc_positions_example_statement.
Proof.
  unfold cc_positions_example_statement.
  assert (HL : least_solution (fun _ => false)
                 (traverse_unit Auto UE.interface CcLeadingRefines.unit_expr)
                 CcLeadingRefines.tables)
    by (apply (LP.check_least_sound _ _ 100); vm_compute; reflexivity).
  split; [ exact HL | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  (* The facts and the code deps as the statement has them. *)
  assert (Hf : CcLeadingRefines.facts
               = traverse_unit Auto UE.interface CcLeadingRefines.unit_expr)
    by reflexivity.
  assert (Hc : CcLeadingRefines.code_deps
               = unit_code_deps Auto UE.interface CcLeadingRefines.unit_expr)
    by reflexivity.
  rewrite Hf, Hc.
  refine (cc_positions_flow3_refines_observably Auto UE.no_local
            UE.interface CcLeadingRefines.unit_expr CcLeadingRefines.tables
            CcLeadingRefines.cannot_change [] [] true (fun _ => false)
            CcLeadingRefines.r _ _ _ _ _ _ _ _ _ _ _ _ _ HL _ _ _ _ _);
    [ intros f Hf'; discriminate Hf' | left; intros f; reflexivity
    | vm_compute; reflexivity .. ].
Qed.
