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
   FlambdaReaperUnboxingRefinesWithin13Spec.v. Nothing here needs review.

   [chain T x z]: [x] is an alias of [z] through aliases of the tables.
   In least tables, a usage [u] of [b] is an alias of [b], and a node is
   an alias of each of its sources ([derivable_chains]); along a chain,
   any source and a source go back, and sources go back where the start
   has no any source ([chain_any_source], [chain_has_source],
   [chain_sources]).

   [no_chain]: the rules alias the witness [w] of a call to its widget
   [a] alone ([alias_of_witness]), and [a] to what the closures among the
   sources of the callee [n] hold at the field of known arity, or to
   anything where [n] has any source ([alias_into] of
   FlambdaReaperLeastProofs.v); a witness [b] at the end of a chain from
   [w] with a parameter number [i] that has a use has a source, so that
   it is among the witnesses of the mask, which then keeps [i]. The usages
   and the sources that [poison_argument_ok] reads are such chains
   ([poison_argument_mask]).

   With no premise on the constants: a witness with a parameter at the
   end of such a chain is a source of what a source of the callee holds
   at the field of known arity ([reach_mask]), whose parameters
   [mask_params_unused] asks to have no usages; the witness of the call
   has no any source, as what has any source and is aliased into the
   widget is held by a closure among the sources of the callee, which
   the mask reads ([witness_no_any_source]); so [site_unused_reached]
   holds ([site_unused_mask]).

   The section [Mask] reads of the tables only [mask_tables]: closed, the
   chains, and the alias or any source that the rules give to a witness
   or to a node that reads a field only, read off the tuples rather than
   off the derivations. Least tables have it ([least_mask_tables], from
   the derivations), and so do the tables of the compiler's schedule
   (FlambdaReaperUnboxingRefinesWithin18MaskProofs.sched_mask_tables). *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaWellFormedSpec FlambdaReaperGraphSpec
  FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperSolutionProofs FlambdaReaperRebuild
  FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperLeast FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin10Spec
  FlambdaReaperUnboxingRefinesWithin12Spec
  FlambdaReaperUnboxingRefinesWithin12ArgsSpec
  FlambdaReaperUnboxingRefinesWithin13Spec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin12ShapeProofs
  FlambdaReaperUnboxingRefinesWithin12ArgsProofs
  FlambdaReaperUnboxingRefinesWithin12KindsProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module LP.
  Import FlambdaReaperLeastProofs.
  Abbreviation least_closed := least_closed (only parsing).
  Abbreviation check_least_sound := check_least_sound (only parsing).
  Abbreviation least_holds := least_holds (only parsing).
  Abbreviation least_derivable := least_derivable (only parsing).
  Abbreviation alias_into := alias_into (only parsing).
  Abbreviation any_source_into := any_source_into (only parsing).
  Abbreviation only_read_into_read_only :=
    only_read_into_read_only (only parsing).
  Abbreviation ro_parameter_base := ro_parameter_base (only parsing).
  Abbreviation read_only := read_only (only parsing).
  Abbreviation traverse_widgets_read_only :=
    traverse_widgets_read_only (only parsing).
End LP.
Module W3P.
  Import FlambdaReaperUnboxingRefinesWithin3Proofs.
  Abbreviation P_alias := P_alias (only parsing).
  Abbreviation in_unused := in_unused (only parsing).
  Abbreviation P_any_source := P_any_source (only parsing).
  Abbreviation P_usages := P_usages (only parsing).
  Abbreviation P_sources := P_sources (only parsing).
End W3P.
Module W12Sh.
  Import FlambdaReaperUnboxingRefinesWithin12ShapeProofs.
  Abbreviation calls_ok_mono := calls_ok_mono (only parsing).
End W12Sh.
Module W12A.
  Import FlambdaReaperUnboxingRefinesWithin12ArgsProofs.
  Abbreviation plain_analysis_within_read_poisoned :=
    plain_analysis_within_read_poisoned (only parsing).
  Abbreviation plain_poisoned_flow3_refines_cc :=
    plain_poisoned_flow3_refines_cc (only parsing).
  Abbreviation plain_poisoned_flow3_observably_local :=
    plain_poisoned_flow3_observably_local (only parsing).
  Abbreviation plain_poisoned_flow3_refines_observably :=
    plain_poisoned_flow3_refines_observably (only parsing).
  Abbreviation plain_poisoned_never_refines_cc :=
    plain_poisoned_never_refines_cc (only parsing).
  Abbreviation plain_poisoned_never_observably_local :=
    plain_poisoned_never_observably_local (only parsing).
  Abbreviation plain_poisoned_never_refines_observably :=
    plain_poisoned_never_refines_observably (only parsing).
  Abbreviation plain_read_nonvalue_poisoned :=
    plain_read_nonvalue_poisoned (only parsing).
End W12A.
Module W12K.
  Import FlambdaReaperUnboxingRefinesWithin12KindsProofs.
  Abbreviation plain_read_kinded_poisoned :=
    plain_read_kinded_poisoned (only parsing).
End W12K.

Local Abbreviation consts := Node_all_constants.
Local Abbreviation known := (Field_call_witness Known_arity_code_pointer).

(* ======================================================================== *)
(* Chains of aliases                                                        *)
(* ======================================================================== *)

Section Chains.

Variable F : facts.
Variable T : tables.
Hypothesis HL : least_solution (fun _ => false) F T.

Local Abbreviation S := (solution_of_tables T).
Local Abbreviation G := (graph_of_facts F).
Local Abbreviation D := (derivable (fun _ => false) G S).

(* [x] is an alias of [z] through aliases of the tables. *)
Inductive chain : node -> node -> Prop :=
  | ch_refl : ∀ x, chain x x
  | ch_step : ∀ x y z, s_alias S x y = true -> chain y z -> chain x z.

Lemma chain_snoc (x y z : node) :
  chain x y -> s_alias S y z = true -> chain x z.
Proof.
  induction 1 as [x | x y' y Hxy Hc IH]; intros H.
  - eapply ch_step; [ exact H | apply ch_refl ].
  - eapply ch_step; [ exact Hxy | exact (IH H) ].
Qed.

(* A usage [u] of [b] is an alias of [b]; [x] is an alias of each of its
   sources. *)
Lemma derivable_chains (a : atom) :
  D a ->
  match a with
  | Atom_usages b u => chain u b
  | Atom_sources x s => chain x s
  | _ => True
  end.
Proof.
  induction 1; cbn beta iota in *; try exact I; try apply ch_refl;
    match goal with
    | IH : chain ?u ?t, Ha : D (Atom_alias ?t ?f) |- chain ?u ?f =>
      exact (chain_snoc _ _ _ IH (LP.least_holds _ _ _ HL _ Ha))
    | IH : chain ?f ?s, Ha : D (Atom_alias ?t ?f) |- chain ?t ?s =>
      exact (ch_step _ _ _ (LP.least_holds _ _ _ HL _ Ha) IH)
    end.
Qed.

Lemma usages_chain (b u : node) : s_usages S b u = true -> chain u b.
Proof.
  intros H.
  exact (derivable_chains _ (LP.least_derivable _ _ _ HL (Atom_usages b u) H)).
Qed.

Lemma sources_chain (x s : node) : s_sources S x s = true -> chain x s.
Proof.
  intros H.
  exact (derivable_chains _
           (LP.least_derivable _ _ _ HL (Atom_sources x s) H)).
Qed.

End Chains.

(* Along a chain, closed tables carry any source and sources back, and a
   source forward. *)
Section ChainsGen.

Variable F : facts.
Variable T : tables.
Hypothesis Hc :
  closed (fun _ => false) (graph_of_facts F) (solution_of_tables T).

Local Abbreviation S := (solution_of_tables T).

Lemma chain_any_source (p q : node) :
  chain T p q -> s_any_source S q = true -> s_any_source S p = true.
Proof.
  induction 1 as [x | x y z Hxy Hch IH]; intros H; [ exact H | ].
  exact (any_source_alias _ _ _ Hc y x Hxy (IH H)).
Qed.

Lemma chain_has_source (p q : node) :
  chain T p q -> s_has_source S q = true -> s_has_source S p = true.
Proof.
  induction 1 as [x | x y z Hxy Hch IH]; intros H; [ exact H | ].
  exact (has_source_alias _ _ _ Hc y x (IH H) Hxy).
Qed.

Lemma chain_sources (p q s : node) :
  chain T p q -> s_sources S q s = true -> s_any_source S p = false ->
  s_sources S p s = true.
Proof.
  induction 1 as [x | x y z Hxy Hch IH]; intros H Hp; [ exact H | ].
  assert (Hy : s_any_source S y = false).
  { destruct (s_any_source S y) eqn:E; [ | reflexivity ].
    rewrite (any_source_alias _ _ _ Hc y x Hxy E) in Hp. discriminate. }
  exact (sources_alias _ _ _ Hc y x s (IH H Hy) Hy Hxy Hp).
Qed.

End ChainsGen.

(* ======================================================================== *)
(* The witness of a call                                                    *)
(* ======================================================================== *)

(* What [witness_only_from F w a] says, fact by fact. *)
Record only_from (F : facts) (w a : node) : Prop := {
  of_alias : ∀ from, In (w, from) (f_alias F) -> from = a;
  of_propagate : ∀ c from, In (c, w, from) (f_propagate F) -> from = a;
  of_if_any_source : ∀ c from, ~ In (c, w, from) (f_alias_if_any_source F);
  of_accessor : ∀ r b, ~ In (w, r, b) (f_accessor F);
  of_parameter_to : ∀ b i, ~ In (b, i, w) (f_parameter F);
  of_parameter_base : ∀ i t, ~ In (w, i, t) (f_parameter F);
  of_use : ∀ from, ~ In (w, from) (f_use F);
  of_any_source : ~ In w (f_any_source F);
  of_zero_alloc : ~ In w (f_zero_alloc_source F);
  of_if_used : ∀ c, ~ In (c, w) (f_any_source_if_used F)
}.

Lemma witness_only_from_spec (F : facts) (w a : node) :
  witness_only_from F w a = true -> only_from F w a.
Proof.
  unfold witness_only_from. intros H.
  apply andb_true_iff in H as [H Hiu].
  apply andb_true_iff in H as [H Hza].
  apply andb_true_iff in H as [H Has].
  apply andb_true_iff in H as [H Hu].
  apply andb_true_iff in H as [H Hp].
  apply andb_true_iff in H as [H Hac].
  apply andb_true_iff in H as [H Hias].
  apply andb_true_iff in H as [Hal Hpr].
  rewrite forallb_forall in Hal, Hpr, Hias, Hac, Hp, Hu, Hiu.
  apply negb_true_iff in Has, Hza.
  constructor.
  - intros from Hin. specialize (Hal _ Hin). cbv beta iota in Hal.
    rewrite node_eqb_refl in Hal. apply node_eqb_eq. exact Hal.
  - intros c from Hin. specialize (Hpr _ Hin). cbv beta iota in Hpr.
    rewrite node_eqb_refl in Hpr. apply node_eqb_eq. exact Hpr.
  - intros c from Hin. specialize (Hias _ Hin). cbv beta iota in Hias.
    rewrite node_eqb_refl in Hias. discriminate.
  - intros r b Hin. specialize (Hac _ Hin). cbv beta iota in Hac.
    rewrite node_eqb_refl in Hac. discriminate.
  - intros b i Hin. specialize (Hp _ Hin). cbv beta iota in Hp.
    rewrite node_eqb_refl in Hp. discriminate.
  - intros i t Hin. specialize (Hp _ Hin). cbv beta iota in Hp.
    rewrite node_eqb_refl, orb_true_r in Hp. discriminate.
  - intros from Hin. specialize (Hu _ Hin). cbv beta iota in Hu.
    rewrite node_eqb_refl in Hu. discriminate.
  - intros Hin. apply (proj2 (mem_node_In _ _)) in Hin. congruence.
  - intros Hin. apply (proj2 (mem_node_In _ _)) in Hin. congruence.
  - intros c Hin. specialize (Hiu _ Hin). cbv beta iota in Hiu.
    rewrite node_eqb_refl in Hiu. discriminate.
Qed.

(* What the proofs below read of the tables: they are closed, have the
   chains of aliases, and the rules give an alias or any source to a
   witness, and to a node that reads a field only, as in least tables
   ([least_mask_tables]). The tables of the compiler's schedule have them
   too (FlambdaReaperUnboxingRefinesWithin18MaskProofs.v). *)
Definition mask_tables (F : facts) (T : tables) : Prop :=
  closed (fun _ => false) (graph_of_facts F) (solution_of_tables T)
  ∧ (∀ b u, s_usages (solution_of_tables T) b u = true -> chain T u b)
  ∧ (∀ x s, s_sources (solution_of_tables T) x s = true -> chain T x s)
  ∧ (∀ w a from, only_from F w a ->
       s_alias (solution_of_tables T) w from = true -> from = a)
  ∧ (∀ w a, only_from F w a ->
       s_any_source (solution_of_tables T) w = true ->
       ∃ from, s_alias (solution_of_tables T) w from = true
               ∧ s_any_source (solution_of_tables T) from = true)
  ∧ (∀ x f base ifas, LP.read_only F x f base ifas -> ∀ from,
       s_alias (solution_of_tables T) x from = true ->
       (∃ b, In (b, f, from) (f_constructor F)
             ∧ s_usages (solution_of_tables T) b base = true)
       ∨ (∃ bs, s_sources (solution_of_tables T) base bs = true
                ∧ In (bs, f, from) (f_constructor F))
       ∨ (ifas = true ∧ s_any_source (solution_of_tables T) base = true))
  ∧ (∀ x f base ifas, LP.read_only F x f base ifas ->
       s_any_source (solution_of_tables T) x = true ->
       (∃ from, s_alias (solution_of_tables T) x from = true
                ∧ s_any_source (solution_of_tables T) from = true)
       ∨ s_any_source (solution_of_tables T) base = true).

Section Mask.

Variable F : facts.
Variable T : tables.
Hypothesis HM : mask_tables F T.

Local Abbreviation S := (solution_of_tables T).
Local Abbreviation G := (graph_of_facts F).

Lemma mg_closed : closed (fun _ => false) G S.
Proof. exact (proj1 HM). Qed.

Lemma mg_usages_chain (b u : node) : s_usages S b u = true -> chain T u b.
Proof. exact (proj1 (proj2 HM) b u). Qed.

Lemma mg_sources_chain (x s : node) : s_sources S x s = true -> chain T x s.
Proof. exact (proj1 (proj2 (proj2 HM)) x s). Qed.

Lemma mg_alias_of_witness (w a from : node) :
  only_from F w a -> s_alias S w from = true -> from = a.
Proof. exact (proj1 (proj2 (proj2 (proj2 HM))) w a from). Qed.

Lemma mg_witness_any_source (w a : node) :
  only_from F w a -> s_any_source S w = true ->
  ∃ from, s_alias S w from = true ∧ s_any_source S from = true.
Proof. exact (proj1 (proj2 (proj2 (proj2 (proj2 HM)))) w a). Qed.

Lemma mg_alias_into_ro (x : node) (f : field) (base : node) (ifas : bool) :
  LP.read_only F x f base ifas -> ∀ from,
  s_alias S x from = true ->
  (∃ b, In (b, f, from) (f_constructor F) ∧ s_usages S b base = true)
  ∨ (∃ bs, s_sources S base bs = true ∧ In (bs, f, from) (f_constructor F))
  ∨ (ifas = true ∧ s_any_source S base = true).
Proof.
  exact (proj1 (proj2 (proj2 (proj2 (proj2 (proj2 HM))))) x f base ifas).
Qed.

Lemma mg_any_source_into_ro (x : node) (f : field) (base : node)
    (ifas : bool) :
  LP.read_only F x f base ifas ->
  s_any_source S x = true ->
  (∃ from, s_alias S x from = true ∧ s_any_source S from = true)
  ∨ s_any_source S base = true.
Proof.
  exact (proj2 (proj2 (proj2 (proj2 (proj2 (proj2 HM))))) x f base ifas).
Qed.

(* A node with any usage reads the code id off [w]: [w] has a use. *)
Lemma called_used (w : node) :
  witness_called F w = true -> s_has_usage S w = true.
Proof.
  pose proof mg_closed as Hc.
  unfold witness_called. intros H.
  apply existsb_exists in H as ([[c f] b] & Hin & H).
  apply andb_true_iff in H as [H Hu]. apply andb_true_iff in H as [Hf Hb].
  apply field_eqb_eq in Hf. apply node_eqb_eq in Hb. subst f b.
  apply mem_node_In in Hu.
  apply (has_usage_accessor _ _ _ Hc c Field_code_id_of_call_witness w);
    [ | exact Hin ].
  apply (has_usage_any _ _ _ Hc). exact (any_usage_input _ _ _ Hc c Hu).
Qed.

(* The witnesses that [w] reaches have no parameter number [i] with a
   use, where [w] is only an alias of [a], read off [n] with the field of
   known arity, and the mask of a call off [n] drops [i]. *)
Lemma no_chain (w a n b t : node) (i : nat) :
  check_widgets_read_only F = true ->
  In (a, known, n) (f_accessor F) ->
  only_from F w a ->
  known_mask_drops F S n i = true ->
  In (b, i, t) (f_parameter F) -> s_has_usage S t = true ->
  chain T w b -> False.
Proof.
  intros Hcw Hacc Ho Hm Hp Ht Hch.
  pose proof mg_closed as Hc.
  assert (Hro : LP.read_only F a known n true).
  { unfold check_widgets_read_only in Hcw. rewrite forallb_forall in Hcw.
    specialize (Hcw _ Hacc). cbv beta iota in Hcw.
    rewrite field_eqb_refl in Hcw.
    exact (LP.only_read_into_read_only _ _ _ _ _ Hcw). }
  unfold known_mask_drops, get_direct_sources in Hm.
  destruct (s_any_source S n) eqn:En; [ discriminate Hm | ].
  unfold get_field_sources in Hm.
  match type of Hm with
  | context [if ?c then _ else _] => destruct c eqn:Ey; [ discriminate Hm | ]
  end.
  cbn beta iota in Hm. apply negb_true_iff in Hm.
  assert (Hb : s_has_source S b = true)
    by exact (has_source_parameter _ _ _ Hc t i b Ht Hp).
  inversion Hch as [x Ex | x y z Hxy Hyb]; subst.
  { exact (of_parameter_base _ _ _ Ho i t Hp). }
  pose proof (mg_alias_of_witness w a y Ho Hxy) as ->.
  inversion Hyb as [x Ex | x y' z Hay Hy'b]; subst.
  { exact (LP.ro_parameter_base _ _ _ _ _ Hro i t Hp). }
  assert (Hxs : ∃ x, In (x, known, y') (f_constructor F)
                     ∧ s_sources S n x = true).
  { destruct (mg_alias_into_ro a known n true Hro y' Hay)
      as [(x & Hx & Hu) | [(x & Hs & Hx) | [_ Has]]].
    - exists x. split; [ exact Hx | ].
      pose proof (mg_usages_chain _ _ Hu) as Hnx.
      cbn beta iota in Hnx.
      destruct (s_any_source S x) eqn:Ex.
      { rewrite (chain_any_source F T mg_closed n x Hnx Ex) in En.
        discriminate. }
      exact (chain_sources F T mg_closed n x x Hnx
               (sources_constructor _ _ _ Hc y' known x Hx Ex) En).
    - exists x. split; [ exact Hx | ].
      exact Hs.
    - pose proof Has as Has'.
      cbn [holds] in Has'. rewrite Has' in En. discriminate. }
  destruct Hxs as (x & Hx & Hsx).
  assert (Hys : s_has_source S y' = true)
    by exact (chain_has_source F T mg_closed y' b Hy'b Hb).
  assert (Hhx : s_has_source S x = true)
    by exact (has_source_constructor _ _ _ Hc y' known x Hys Hx).
  destruct (s_any_source S y') eqn:Eay.
  { apply not_true_iff_false in Ey. apply Ey.
    apply existsb_exists. exists (x, known, y'). split; [ exact Hx | ].
    cbn beta iota. rewrite Hsx, Hhx, field_eqb_refl, Eay. reflexivity. }
  destruct (s_any_source S b) eqn:Eab.
  { rewrite (chain_any_source F T mg_closed y' b Hy'b Eab) in Eay.
    discriminate. }
  assert (Hyb' : s_sources S y' b = true)
    by exact (chain_sources F T mg_closed y' b b Hy'b
                (sources_parameter _ _ _ Hc t i b Hp Eab) Eay).
  apply not_true_iff_false in Hm. apply Hm. unfold cofield_has_use.
  apply existsb_exists. exists (b, i, t). split; [ exact Hp | ].
  cbn beta iota. rewrite Nat.eqb_refl, Ht, !andb_true_r.
  apply existsb_exists. exists (x, known, y'). split; [ exact Hx | ].
  cbn beta iota. rewrite Hsx, Hhx, field_eqb_refl, Hyb', Hb. reflexivity.
Qed.

(* An argument given poison at a site that [site_dropped] accepts meets
   [poison_argument_ok]. *)
Lemma poison_argument_mask (f : node) (i : nat) (w : node) :
  check_widgets_read_only F = true ->
  In (f, i, w) (f_argument F) ->
  site_dropped F T i w = true ->
  poison_argument_ok F T consts i w = true.
Proof.
  intros Hcw Hin Hsd.
  unfold site_dropped in Hsd. apply andb_true_iff in Hsd as [Hsd Hcall].
  apply existsb_exists in Hsd as ([[a fl] n] & Hacc & Hsd).
  apply andb_true_iff in Hsd as [Hsd Hm].
  apply andb_true_iff in Hsd as [Hf Ho].
  apply field_eqb_eq in Hf. subst fl. apply witness_only_from_spec in Ho.
  unfold poison_argument_ok. rewrite node_eqb_refl. cbn [andb].
  apply andb_true_iff. split; [ apply andb_true_iff; split | ].
  - apply existsb_exists. exists (f, i, w). split; [ exact Hin | ].
    cbn beta iota. rewrite Nat.eqb_refl, node_eqb_refl. reflexivity.
  - exact (called_used w Hcall).
  - apply forallb_forall. intros [[b i'] t] Hp. cbv beta iota.
    destruct (s_has_usage S t) eqn:Ht.
    + destruct (Nat.eqb i' i) eqn:Ei; [ | reflexivity ].
      apply Nat.eqb_eq in Ei. subst i'.
      rewrite (W3P.P_usages F T b w), (W3P.P_sources F T w b).
      destruct (s_usages S b w) eqn:Eu.
      { exfalso.
        exact (no_chain w a n b t i Hcw Hacc Ho Hm Hp Ht
                 (mg_usages_chain b w Eu)). }
      destruct (s_sources S w b) eqn:Es.
      { exfalso.
        exact (no_chain w a n b t i Hcw Hacc Ho Hm Hp Ht
                 (mg_sources_chain w b Es)). }
      reflexivity.
    + assert (Ha : s_alias (solution_of_tables (poisoned_tables F T)) t consts
                   = true).
      { apply W3P.P_alias. right. split; [ reflexivity | ].
        apply W3P.in_unused. split; [ | exact Ht ].
        apply in_or_app. right. unfold nodes_of_facts.
        rewrite !in_app_iff. right; right; right; right; right; left.
        apply in_flat_map. exists (b, i', t).
        split; [ exact Hp | right; left; reflexivity ]. }
      rewrite Ha, orb_true_r. reflexivity.
Qed.

(* What [known_mask_drops] says. *)
Lemma mask_drops_spec (n : node) (i : nat) :
  known_mask_drops F S n i = true ->
  s_any_source S n = false
  ∧ (∀ x y, In (x, known, y) (f_constructor F) -> s_sources S n x = true ->
       s_has_source S x = true -> s_any_source S y = false).
Proof.
  intros Hm. unfold known_mask_drops, get_direct_sources in Hm.
  destruct (s_any_source S n) eqn:En; [ discriminate Hm | ].
  split; [ reflexivity | ].
  unfold get_field_sources in Hm.
  match type of Hm with
  | context [if ?c then _ else _] => destruct c eqn:Ey; [ discriminate Hm | ]
  end.
  intros x y Hx Hsx Hhx. destruct (s_any_source S y) eqn:Eay; [ | reflexivity ].
  apply not_true_iff_false in Ey. exfalso. apply Ey.
  apply existsb_exists. exists (x, known, y). split; [ exact Hx | ].
  cbn beta iota. rewrite Hsx, Hhx, field_eqb_refl, Eay. reflexivity.
Qed.

(* A witness with a parameter at the end of a chain from [w] is a source
   of what a source of [n] holds at the field of known arity. *)
Lemma reach_mask (w a n b t : node) (i j : nat) :
  check_widgets_read_only F = true ->
  In (a, known, n) (f_accessor F) ->
  only_from F w a ->
  known_mask_drops F S n i = true ->
  In (b, j, t) (f_parameter F) ->
  chain T w b ->
  ∃ x y, In (x, known, y) (f_constructor F) ∧ s_sources S n x = true
         ∧ s_sources S y b = true.
Proof.
  intros Hcw Hacc Ho Hm Hp Hch.
  pose proof mg_closed as Hc.
  destruct (mask_drops_spec n i Hm) as [En Hny].
  assert (Hro : LP.read_only F a known n true).
  { unfold check_widgets_read_only in Hcw. rewrite forallb_forall in Hcw.
    specialize (Hcw _ Hacc). cbv beta iota in Hcw.
    rewrite field_eqb_refl in Hcw.
    exact (LP.only_read_into_read_only _ _ _ _ _ Hcw). }
  inversion Hch as [x Ex | x y z Hxy Hyb]; subst.
  { exfalso. exact (of_parameter_base _ _ _ Ho j t Hp). }
  pose proof (mg_alias_of_witness w a y Ho Hxy) as ->.
  inversion Hyb as [x Ex | x y' z Hay Hy'b]; subst.
  { exfalso. exact (LP.ro_parameter_base _ _ _ _ _ Hro j t Hp). }
  assert (Hxs : ∃ x, In (x, known, y') (f_constructor F)
                     ∧ s_sources S n x = true).
  { destruct (mg_alias_into_ro a known n true Hro y' Hay)
      as [(x & Hx & Hu) | [(x & Hs & Hx) | [_ Has]]].
    - exists x. split; [ exact Hx | ].
      pose proof (mg_usages_chain _ _ Hu) as Hnx.
      cbn beta iota in Hnx.
      destruct (s_any_source S x) eqn:Ex.
      { rewrite (chain_any_source F T mg_closed n x Hnx Ex) in En.
        discriminate. }
      exact (chain_sources F T mg_closed n x x Hnx
               (sources_constructor _ _ _ Hc y' known x Hx Ex) En).
    - exists x. split; [ exact Hx | ].
      exact Hs.
    - pose proof Has as Has'.
      cbn [holds] in Has'. rewrite Has' in En. discriminate. }
  destruct Hxs as (x & Hx & Hsx).
  exists x, y'. split; [ exact Hx | split; [ exact Hsx | ] ].
  destruct (s_any_source S y') eqn:Eay.
  { exfalso.
    assert (Hhy : s_has_source S y' = true)
      by exact (has_source_any _ _ _ Hc y' Eay).
    rewrite (Hny x y' Hx Hsx
               (has_source_constructor _ _ _ Hc y' known x Hhy Hx)) in Eay.
    discriminate. }
  destruct (s_any_source S b) eqn:Eab.
  { rewrite (chain_any_source F T mg_closed y' b Hy'b Eab) in Eay.
    discriminate. }
  exact (chain_sources F T mg_closed y' b b Hy'b
           (sources_parameter _ _ _ Hc t j b Hp Eab) Eay).
Qed.

(* The witness has no any source where the mask of its callee drops a
   position. *)
Lemma witness_no_any_source (w a n : node) (i : nat) :
  check_widgets_read_only F = true ->
  In (a, known, n) (f_accessor F) ->
  only_from F w a ->
  known_mask_drops F S n i = true ->
  s_any_source S w = false.
Proof.
  intros Hcw Hacc Ho Hm.
  pose proof mg_closed as Hc.
  destruct (mask_drops_spec n i Hm) as [En Hny].
  assert (Hro : LP.read_only F a known n true).
  { unfold check_widgets_read_only in Hcw. rewrite forallb_forall in Hcw.
    specialize (Hcw _ Hacc). cbv beta iota in Hcw.
    rewrite field_eqb_refl in Hcw.
    exact (LP.only_read_into_read_only _ _ _ _ _ Hcw). }
  destruct (s_any_source S w) eqn:Ew; [ exfalso | reflexivity ].
  (* What has any source and is aliased into [a]. *)
  assert (Ha : ∀ y', s_alias S a y' = true -> s_any_source S y' = true ->
                     False).
  { intros y' Hay Hy.
    destruct (mg_alias_into_ro a known n true Hro y' Hay)
      as [(x & Hx & Hu) | [(x & Hsx & Hx) | [_ Has]]].
    - pose proof (mg_usages_chain _ _ Hu) as Hnx.
      destruct (s_any_source S x) eqn:Ex.
      { rewrite (chain_any_source F T mg_closed n x Hnx Ex) in En.
        discriminate. }
      pose proof (chain_sources F T mg_closed n x x Hnx
                    (sources_constructor _ _ _ Hc y' known x Hx Ex) En)
        as Hsx.
      pose proof (has_source_any _ _ _ Hc y' Hy) as Hhy.
      rewrite (Hny x y' Hx Hsx
                 (has_source_constructor _ _ _ Hc y' known x Hhy Hx)) in Hy.
      discriminate.
    - pose proof (has_source_any _ _ _ Hc y' Hy) as Hhy.
      rewrite (Hny x y' Hx Hsx
                 (has_source_constructor _ _ _ Hc y' known x Hhy Hx)) in Hy.
      discriminate.
    - rewrite Has in En. discriminate. }
  destruct (mg_witness_any_source w a Ho Ew) as (f & Hal & Hf).
  pose proof (mg_alias_of_witness w a f Ho Hal) as ->.
  destruct (mg_any_source_into_ro a known n true Hro Hf)
    as [(y' & Hay & Hy') | Hn];
    [ exact (Ha y' Hay Hy') | rewrite Hn in En; discriminate ].
Qed.

(* An argument given poison at a site that [site_dropped_unused] accepts
   meets what [poison_args_unused] asks there. *)
Lemma site_unused_mask (f : node) (i : nat) (w : node) :
  check_widgets_read_only F = true ->
  In (f, i, w) (f_argument F) ->
  site_dropped_unused F T i w = true ->
  site_unused_reached F T i w = true.
Proof.
  intros Hcw Hin Hsd.
  unfold site_dropped_unused in Hsd. apply andb_true_iff in Hsd as [Hsd Hcall].
  apply existsb_exists in Hsd as ([[a fl] n] & Hacc & Hsd).
  apply andb_true_iff in Hsd as [Hsd Hpu].
  apply andb_true_iff in Hsd as [Hsd Hm].
  apply andb_true_iff in Hsd as [Hf Ho'].
  apply field_eqb_eq in Hf. subst fl.
  pose proof (witness_only_from_spec _ _ _ Ho') as Ho.
  assert (Hsd' : site_dropped F T i w = true).
  { unfold site_dropped. rewrite Hcall, andb_true_r.
    apply existsb_exists. exists (a, known, n). split; [ exact Hacc | ].
    cbn beta iota. rewrite field_eqb_refl, Ho', Hm. reflexivity. }
  unfold site_unused_reached.
  rewrite (poison_argument_mask f i w Hcw Hin Hsd'). cbn [andb].
  apply andb_true_iff. split.
  - apply negb_true_iff.
    destruct (s_any_source (solution_of_tables (poisoned_tables F T)) w)
      eqn:E; [ exfalso | reflexivity ].
    apply W3P.P_any_source in E as [E | E].
    + rewrite (witness_no_any_source w a n i Hcw Hacc Ho Hm) in E.
      discriminate.
    + apply W3P.in_unused in E as [_ E].
      rewrite (called_used w Hcall) in E. discriminate.
  - apply forallb_forall. intros [[b i'] t] Hp. cbv beta iota.
    destruct (Nat.eqb i' i) eqn:Ei; [ | reflexivity ].
    apply Nat.eqb_eq in Ei. subst i'. cbn [andb].
    assert (Hch : (s_usages S b w && negb (s_any_usage S b)
                   || s_sources S w b) = true -> chain T w b).
    { intros H. apply orb_true_iff in H as [H | H].
      - apply andb_true_iff in H as [H _].
        exact (mg_usages_chain b w H).
      - exact (mg_sources_chain w b H). }
    destruct (s_usages S b w && negb (s_any_usage S b) || s_sources S w b)
      eqn:Er; [ | reflexivity ].
    cbn [negb orb].
    destruct (reach_mask w a n b t i i Hcw Hacc Ho Hm Hp (Hch eq_refl))
      as (x & y & Hx & Hsx & Hsy).
    unfold mask_params_unused in Hpu. rewrite forallb_forall in Hpu.
    specialize (Hpu _ Hp). cbv beta iota in Hpu.
    rewrite Nat.eqb_refl in Hpu. cbn [andb] in Hpu.
    assert (Hex : existsb
                    (fun '(x0, f0, y0) =>
                       field_eqb f0 known && s_sources S n x0
                       && s_sources S y0 b)
                    (f_constructor F) = true).
    { apply existsb_exists. exists (x, known, y). split; [ exact Hx | ].
      cbn beta iota. rewrite field_eqb_refl, Hsx, Hsy. reflexivity. }
    rewrite Hex in Hpu. exact Hpu.
Qed.

End Mask.

(* ======================================================================== *)
(* In least tables                                                          *)
(* ======================================================================== *)

Section MaskLeast.

Variable F : facts.
Variable T : tables.
Hypothesis HL : least_solution (fun _ => false) F T.

Local Abbreviation S := (solution_of_tables T).
Local Abbreviation G := (graph_of_facts F).
Local Abbreviation D := (derivable (fun _ => false) G S).

(* The rules alias [w] to [a] only. *)
Lemma alias_of_witness (w a from : node) :
  only_from F w a -> D (Atom_alias w from) -> from = a.
Proof.
  intros Ho Hd. inversion Hd; subst; cbn [graph_of_facts g_alias
    g_propagate g_alias_if_any_source g_accessor g_parameter] in *;
    try discriminate;
    match goal with
    | Ho : only_from F ?x _, H : In (?x, _) (f_alias F) |- _ =>
      exact (of_alias _ _ _ Ho _ H)
    | Ho : only_from F ?x _, H : In (_, ?x, _) (f_propagate F) |- _ =>
      exact (of_propagate _ _ _ Ho _ _ H)
    | Ho : only_from F ?x _, H : In (_, ?x, _) (f_alias_if_any_source F)
      |- _ =>
      exfalso; exact (of_if_any_source _ _ _ Ho _ _ H)
    | Ho : only_from F ?x _, H : In (?x, _, _) (f_accessor F) |- _ =>
      exfalso; exact (of_accessor _ _ _ Ho _ _ H)
    | Ho : only_from F ?x _, H : In (_, _, ?x) (f_parameter F) |- _ =>
      exfalso; exact (of_parameter_to _ _ _ Ho _ _ H)
    | H : derivable _ _ _ (Atom_reading_field _ _) |- _ =>
      inversion H; subst; discriminate
    end.
Qed.

Lemma least_mask_tables : mask_tables F T.
Proof.
  refine (conj (LP.least_closed _ _ _ HL)
            (conj (usages_chain F T HL)
               (conj (sources_chain F T HL) (conj _ (conj _ (conj _ _)))))).
  - intros w a from Ho H.
    exact (alias_of_witness w a from Ho
             (LP.least_derivable _ _ _ HL (Atom_alias w from) H)).
  - intros w a Ho Ew.
    pose proof (LP.least_derivable _ _ _ HL (Atom_any_source w) Ew) as Hd.
    inversion Hd; subst; cbn [graph_of_facts g_any_source g_zero_alloc_source
      g_any_source_if_used g_parameter g_accessor g_use] in *;
      match goal with
      | H : In w (f_any_source F) |- _ =>
        exfalso; exact (of_any_source _ _ _ Ho H)
      | H : In w (f_zero_alloc_source F) |- _ =>
        exfalso; exact (of_zero_alloc _ _ _ Ho H)
      | H : In (_, w) (f_any_source_if_used F) |- _ =>
        exfalso; exact (of_if_used _ _ _ Ho _ H)
      | H : In (_, _, w) (f_parameter F) |- _ =>
        exfalso; exact (of_parameter_to _ _ _ Ho _ _ H)
      | H : In (w, _, _) (f_accessor F) |- _ =>
        exfalso; exact (of_accessor _ _ _ Ho _ _ H)
      | H : In (w, _) (f_use F) |- _ => exfalso; exact (of_use _ _ _ Ho _ H)
      | Hal : D (Atom_alias w ?f), Hf : D (Atom_any_source ?f) |- _ =>
        exists f;
        split; [ exact (LP.least_holds _ _ _ HL _ Hal)
               | exact (LP.least_holds _ _ _ HL _ Hf) ]
      end.
  - intros x f base ifas Hro from H.
    destruct (LP.alias_into _ _ T _ _ _ _ Hro eq_refl from
                (LP.least_derivable _ _ _ HL (Atom_alias x from) H))
      as [(b & Hb & Hu & _) | [(bs & Hs & _ & Hbs) | [Hi Has]]].
    + left. exists b.
      split; [ exact Hb | exact (LP.least_holds _ _ _ HL _ Hu) ].
    + right; left. exists bs.
      split; [ exact (LP.least_holds _ _ _ HL _ Hs) | exact Hbs ].
    + right; right.
      split; [ exact Hi | exact (LP.least_holds _ _ _ HL _ Has) ].
  - intros x f base ifas Hro H.
    destruct (LP.any_source_into _ _ T _ _ _ _ Hro
                (LP.least_derivable _ _ _ HL (Atom_any_source x) H))
      as [(from & Hal & Has) | Hb].
    + left. exists from.
      split; [ exact (LP.least_holds _ _ _ HL _ Hal)
             | exact (LP.least_holds _ _ _ HL _ Has) ].
    + right. exact (LP.least_holds _ _ _ HL _ Hb).
Qed.

End MaskLeast.

Theorem poison_argument_of_mask : poison_argument_of_mask_statement.
Proof.
  intros F T f i w HL.
  exact (poison_argument_mask F T (least_mask_tables F T HL) f i w).
Qed.

Lemma poison_args_of_sites_g (F : facts) (T : tables) (n : node) :
  mask_tables F T ->
  check_widgets_read_only F = true ->
  dropped_sites_ok F T n = true ->
  poison_args_ok F T n = true.
Proof.
  intros HL Hcw H. unfold dropped_sites_ok in H. unfold poison_args_ok.
  rewrite forallb_forall in H |- *. intros [[f i] w] Hin.
  specialize (H _ Hin). cbv beta iota in H |- *.
  destruct (node_eqb f n); [ | reflexivity ]. cbn [negb orb] in H |- *.
  apply orb_true_iff in H as [H | H]; [ | exact H ].
  exact (poison_argument_mask F T HL f i w Hcw Hin H).
Qed.

Theorem poison_args_of_sites : poison_args_of_sites_statement.
Proof.
  intros F T n HL.
  exact (poison_args_of_sites_g F T n (least_mask_tables F T HL)).
Qed.

Lemma sites_of_args (F : facts) (T : tables) (n : node) :
  poison_args_ok F T n = true -> dropped_sites_ok F T n = true.
Proof.
  unfold poison_args_ok, dropped_sites_ok. intros H.
  rewrite forallb_forall in H |- *. intros [[f i] w] Hf.
  specialize (H _ Hf). cbv beta iota in H |- *.
  destruct (node_eqb f n); [ | reflexivity ]. cbn [negb orb] in H |- *.
  rewrite H, orb_true_r. reflexivity.
Qed.

Theorem dropped_masked_of_reached : dropped_masked_of_reached_statement.
Proof.
  intros F T ap. unfold dropped_reached, dropped_masked.
  destruct (ap_callee ap) as [x0 | y0 | c0]; try (intros; reflexivity);
    intros H; rewrite forallb_forall in H |- *;
    intros [keep s1] Hin; specialize (H _ Hin); cbv beta iota in H |- *;
    destruct keep; try reflexivity; cbn [orb] in H |- *;
    destruct s1; try reflexivity;
    (destruct (negb (s_has_usage (solution_of_tables T) _)); [ reflexivity | ]);
    cbn [orb] in H |- *; exact (sites_of_args F T _ H).
Qed.

Lemma dropped_reached_of_masked_g (F : facts) (T : tables)
    (ap : apply_expr) :
  mask_tables F T ->
  check_widgets_read_only F = true ->
  dropped_masked F T ap = true ->
  dropped_reached F T ap = true.
Proof.
  intros HL Hcw. unfold dropped_masked, dropped_reached.
  destruct (ap_callee ap) as [x0 | y0 | c0]; try (intros; reflexivity);
    intros H; rewrite forallb_forall in H |- *;
    intros [keep s1] Hin; specialize (H _ Hin); cbv beta iota in H |- *;
    destruct keep; try reflexivity; cbn [orb] in H |- *;
    destruct s1; try reflexivity;
    (destruct (negb (s_has_usage (solution_of_tables T) _)); [ reflexivity | ]);
    cbn [orb] in H |- *; exact (poison_args_of_sites_g F T _ HL Hcw H).
Qed.

Theorem dropped_reached_of_masked : dropped_reached_of_masked_statement.
Proof.
  intros F T ap HL.
  exact (dropped_reached_of_masked_g F T ap (least_mask_tables F T HL)).
Qed.

Lemma poison_args_unused_of_sites_g (F : facts) (T : tables) (n : node) :
  mask_tables F T ->
  check_widgets_read_only F = true ->
  dropped_sites_unused F T n = true ->
  poison_args_unused F T n = true.
Proof.
  intros HL Hcw H. unfold dropped_sites_unused in H.
  unfold poison_args_unused.
  rewrite forallb_forall in H |- *. intros [[f i] w] Hin.
  specialize (H _ Hin). cbv beta iota in H |- *.
  destruct (node_eqb f n); [ | reflexivity ]. cbn [negb orb] in H |- *.
  apply orb_true_iff in H as [H | H].
  - exact (site_unused_mask F T HL f i w Hcw Hin H).
  - exact H.
Qed.

Theorem poison_args_unused_of_sites : poison_args_unused_of_sites_statement.
Proof.
  intros F T n HL.
  exact (poison_args_unused_of_sites_g F T n (least_mask_tables F T HL)).
Qed.

Lemma sites_of_args_unused (F : facts) (T : tables) (n : node) :
  poison_args_unused F T n = true -> dropped_sites_unused F T n = true.
Proof.
  unfold poison_args_unused, dropped_sites_unused. intros H.
  rewrite forallb_forall in H |- *. intros [[f i] w] Hf.
  specialize (H _ Hf). cbv beta iota in H |- *.
  destruct (node_eqb f n); [ | reflexivity ]. cbn [negb orb] in H |- *.
  unfold site_unused_reached. rewrite H, orb_true_r. reflexivity.
Qed.

Theorem dropped_unused_masked_of_reached :
  dropped_unused_masked_of_reached_statement.
Proof.
  intros F T ap. unfold dropped_unused_reached, dropped_unused_masked.
  destruct (ap_callee ap) as [x0 | y0 | c0]; try (intros; reflexivity);
    intros H; rewrite forallb_forall in H |- *;
    intros [keep s1] Hin; specialize (H _ Hin); cbv beta iota in H |- *;
    destruct keep; try reflexivity; cbn [orb] in H |- *;
    destruct s1; try reflexivity;
    (destruct (negb (s_has_usage (solution_of_tables T) _)); [ reflexivity | ]);
    cbn [orb] in H |- *; exact (sites_of_args_unused F T _ H).
Qed.

Lemma dropped_unused_reached_of_masked_g (F : facts) (T : tables)
    (ap : apply_expr) :
  mask_tables F T ->
  check_widgets_read_only F = true ->
  dropped_unused_masked F T ap = true ->
  dropped_unused_reached F T ap = true.
Proof.
  intros HL Hcw. unfold dropped_unused_masked, dropped_unused_reached.
  destruct (ap_callee ap) as [x0 | y0 | c0]; try (intros; reflexivity);
    intros H; rewrite forallb_forall in H |- *;
    intros [keep s1] Hin; specialize (H _ Hin); cbv beta iota in H |- *;
    destruct keep; try reflexivity; cbn [orb] in H |- *;
    destruct s1; try reflexivity;
    (destruct (negb (s_has_usage (solution_of_tables T) _)); [ reflexivity | ]);
    cbn [orb] in H |- *;
    exact (poison_args_unused_of_sites_g F T _ HL Hcw H).
Qed.

Theorem dropped_unused_reached_of_masked :
  dropped_unused_reached_of_masked_statement.
Proof.
  intros F T ap HL.
  exact (dropped_unused_reached_of_masked_g F T ap
           (least_mask_tables F T HL)).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Lemma unit_calls_ok_mono (P Q : apply_expr -> bool) (e : expr) :
  (∀ ap, P ap = true -> Q ap = true) ->
  unit_calls_ok P e = true -> unit_calls_ok Q e = true.
Proof.
  intros HPQ. destruct (W12Sh.calls_ok_mono P Q HPQ) as [He _].
  destruct e; cbn [unit_calls_ok]; try apply He.
  intros H. apply andb_true_iff in H as [Hb H].
  rewrite (He _ H), andb_true_r. rewrite forallb_forall in Hb |- *.
  intros [id c | id | s c] Hin; specialize (Hb _ Hin); auto.
Qed.

(* With [Auto], the traversal passes [check_widgets_read_only], so that
   [dropped_masked] gives [dropped_reached] at every call. *)
Lemma masked_reached_g (u : unit_interface) (e : expr) (T : tables) :
  mask_tables (traverse_unit Auto u e) T ->
  unit_calls_ok (dropped_masked (traverse_unit Auto u e) T) e = true ->
  unit_calls_ok (dropped_reached (traverse_unit Auto u e) T) e = true.
Proof.
  intros HL. apply unit_calls_ok_mono. intros ap.
  exact (dropped_reached_of_masked_g _ T ap HL
           (LP.traverse_widgets_read_only u e)).
Qed.

Lemma masked_reached (u : unit_interface) (e : expr) (T : tables) :
  least_solution (fun _ => false) (traverse_unit Auto u e) T ->
  unit_calls_ok (dropped_masked (traverse_unit Auto u e) T) e = true ->
  unit_calls_ok (dropped_reached (traverse_unit Auto u e) T) e = true.
Proof.
  intros HL. exact (masked_reached_g u e T (least_mask_tables _ T HL)).
Qed.

Lemma masked_unused_reached_g (u : unit_interface) (e : expr) (T : tables) :
  mask_tables (traverse_unit Auto u e) T ->
  unit_calls_ok (dropped_unused_masked (traverse_unit Auto u e) T) e = true ->
  unit_calls_ok (dropped_unused_reached (traverse_unit Auto u e) T) e = true.
Proof.
  intros HL. apply unit_calls_ok_mono. intros ap.
  exact (dropped_unused_reached_of_masked_g _ T ap HL
           (LP.traverse_widgets_read_only u e)).
Qed.

Lemma masked_unused_reached (u : unit_interface) (e : expr) (T : tables) :
  least_solution (fun _ => false) (traverse_unit Auto u e) T ->
  unit_calls_ok (dropped_unused_masked (traverse_unit Auto u e) T) e = true ->
  unit_calls_ok (dropped_unused_reached (traverse_unit Auto u e) T) e = true.
Proof.
  intros HL.
  exact (masked_unused_reached_g u e T (least_mask_tables _ T HL)).
Qed.

Ltac masked_unused_tac thm :=
  red; intros;
  match goal with
  | HL : least_solution _ (traverse_unit Auto ?u ?e) ?T,
    Hm : unit_calls_ok (dropped_unused_masked _ _) _ = true |- _ =>
    pose proof (masked_unused_reached u e T HL Hm)
  end;
  eapply thm; eassumption.

Ltac masked_tac thm :=
  red; intros;
  match goal with
  | HL : least_solution _ (traverse_unit Auto ?u ?e) ?T,
    Hm : unit_calls_ok (dropped_masked _ _) _ = true |- _ =>
    pose proof (masked_reached u e T HL Hm)
  end;
  eapply thm; eassumption.

Theorem plain_analysis_within_read_masked :
  plain_analysis_within_read_masked_statement.
Proof. masked_tac W12A.plain_analysis_within_read_poisoned. Qed.

Theorem plain_masked_flow3_refines_cc :
  plain_masked_flow3_refines_cc_statement.
Proof. masked_tac W12A.plain_poisoned_flow3_refines_cc. Qed.

Theorem plain_masked_flow3_observably_local :
  plain_masked_flow3_observably_local_statement.
Proof. masked_tac W12A.plain_poisoned_flow3_observably_local. Qed.

Theorem plain_masked_flow3_refines_observably :
  plain_masked_flow3_refines_observably_statement.
Proof. masked_tac W12A.plain_poisoned_flow3_refines_observably. Qed.

Theorem plain_masked_never_refines_cc :
  plain_masked_never_refines_cc_statement.
Proof. masked_tac W12A.plain_poisoned_never_refines_cc. Qed.

Theorem plain_masked_never_observably_local :
  plain_masked_never_observably_local_statement.
Proof. masked_tac W12A.plain_poisoned_never_observably_local. Qed.

Theorem plain_masked_never_refines_observably :
  plain_masked_never_refines_observably_statement.
Proof. masked_tac W12A.plain_poisoned_never_refines_observably. Qed.

Theorem plain_read_nonvalue_masked : plain_read_nonvalue_masked_statement.
Proof. masked_unused_tac W12A.plain_read_nonvalue_poisoned. Qed.

Theorem plain_read_kinded_masked : plain_read_kinded_masked_statement.
Proof. masked_unused_tac W12K.plain_read_kinded_poisoned. Qed.

(* ======================================================================== *)
(* Examples                                                                 *)
(* ======================================================================== *)

Theorem masked_examples : masked_examples_statement.
Proof.
  unfold masked_examples_statement.
  repeat match goal with
         | |- _ ∧ _ => split; [ vm_compute; reflexivity | ]
         end.
  vm_compute; reflexivity.
Qed.

Theorem dropped_kept_example : dropped_kept_example_statement.
Proof.
  unfold dropped_kept_example_statement.
  split; [ vm_compute; reflexivity | ].
  split.
  { assert (E : static_names code_ids_bound DroppedKeptExample.unit_expr
                = [20%positive; 21%positive])
      by (vm_compute; reflexivity).
    rewrite E. intros id Hid. apply (proj1 (among_In _ _)) in Hid.
    destruct Hid as [<- | [<- | []]]; vm_compute; reflexivity. }
  split; [ vm_compute; reflexivity | ].
  split; [ apply (LP.check_least_sound _ _ 100); vm_compute; reflexivity | ].
  repeat match goal with
         | |- _ ∧ _ => split; [ vm_compute; reflexivity | ]
         end.
  vm_compute; reflexivity.
Qed.
